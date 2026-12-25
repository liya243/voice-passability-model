"""Fine-tuning on the expert's scale. One process = one configuration, 5 folds by voice (or --full 1).

Released recipe: python train.py --teacher lay2exp --seed 0 --full 1 --out final

teacher: expert | mix (expert + listeners) | lay2exp (2 epochs on listeners, then 8 on the expert)
anchors: cis voices as one-sided limits; phon: GTSinger falsetto / speech limits (both off in the released recipe)
pack/x.npy: (n, 80000) float16 windows; pack/meta.csv: kind, spk (pseudonym), expert, lay
"""

import argparse, json, time, numpy as np, pandas as pd, torch, torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from model import ScaleNet

a = argparse.ArgumentParser()
A = a.add_argument
A("--pack", default="pack")
A("--hub", default="utter-project/mHuBERT-147")
A("--teacher", default="expert")
A("--anchors", type=int, default=0)
A("--phon", type=int, default=0)
A("--layers", type=int, default=6)
A("--epochs", type=int, default=8)
A("--seed", type=int, default=0)
A("--lr", type=float, default=3e-5)
A("--bs", type=int, default=16)
A("--folds", type=int, default=5)
A("--full", type=int, default=0)
A("--smoke", type=int, default=0)
A("--out", required=True)
a = a.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
X = np.load(a.pack + "/x.npy", mmap_mode="r")
m = pd.read_csv(a.pack + "/meta.csv")
K = m.kind.values
S = m.spk.astype(str).values


def Net():
    return ScaleNet(a.hub, a.layers)


def aug(x):
    x = x * (10 ** (torch.rand(len(x), 1, device=x.device) * -0.6))
    n = torch.randn_like(x) * x.std(1, keepdim=True) * 10 ** (-(15 + 25 * torch.rand(len(x), 1, device=x.device)) / 20)
    return torch.roll(x, int(torch.randint(-8000, 8000, (1,))), 1) + n * (torch.rand(len(x), 1, device=x.device) < 0.4)


get = lambda i: torch.from_numpy(X[np.sort(i)].astype(np.float32)).to(dev)


def predict(net, i):
    net.eval()
    o = []
    with torch.inference_mode(), torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
        for k in range(0, len(i), 32):
            o.append(net(get(i[k : k + 32])).float().cpu().numpy())
    return np.clip(np.concatenate(o), 0, 100)


def bal(y):  # softened inverse density of the score band
    b = np.minimum(y // 10, 9).astype(int)
    c = np.bincount(b, minlength=10) + 20
    w = 1 / c[b] ** 0.5
    return w / w.mean()


def train(tr_spk_out, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net().to(dev)
    out = set(tr_spk_out)
    inn = np.array([s not in out for s in S])
    e = np.flatnonzero((K == "human") & m.expert.notna() & inn)
    l = np.flatnonzero((K == "human") & m.expert.isna() & m.lay.notna() & inn)
    stages = (
        [("e", a.epochs)]
        if a.teacher == "expert"
        else [("m", a.epochs)] if a.teacher == "mix" else [("l", 2), ("e", a.epochs)]
    )
    hinge = []  # (indices, limit, sign)
    if a.anchors:
        hinge += [(np.flatnonzero((K == "cis_f") & inn), 90, 1), (np.flatnonzero((K == "cis_m") & inn), 15, -1)]
    if a.phon:
        hinge += [
            (np.flatnonzero((K == "gt_m_Falsetto") & inn), 45, -1),
            (np.flatnonzero((K == "gt_f_Paired") & inn), 90, 1),
            (np.flatnonzero((K == "gt_m_Paired") & inn), 15, -1),
        ]
    for st, ep in stages:
        idx = np.sort(dict(e=e, l=l, m=np.r_[e, l])[st])
        y = np.where(m.expert.notna(), m.expert, m.lay).astype(np.float32)[idx]
        w = bal(y)
        steps = (len(idx) // a.bs) * ep if not a.smoke else a.smoke
        opt = torch.optim.AdamW(
            [
                dict(params=[p for p in net.bb.parameters() if p.requires_grad], lr=a.lr),
                dict(params=[p for n, p in net.named_parameters() if not n.startswith("bb.")], lr=5e-4),
            ],
            weight_decay=0.01,
        )
        sch = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1, (s + 1) / (0.1 * steps + 1)) * 0.5 * (1 + np.cos(np.pi * min(1, s / steps)))
        )
        o = []
        net.train()
        for s in range(steps):
            if len(o) < a.bs:
                o = list(rng.permutation(len(idx)))
            b = np.sort([o.pop() for _ in range(a.bs)])
            x = [get(idx[b])]
            H = []
            for i, t, g in hinge:
                j = rng.choice(i, 2 if len(hinge) < 4 else 1 + (t == 45) * 2, replace=False)
                x.append(get(j))
                H.append((len(j), t, g))
            with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
                p = net(aug(torch.cat(x))).float()
            t = torch.from_numpy(y[b]).to(dev)
            ww = torch.from_numpy(w[b].astype(np.float32)).to(dev)
            q = p[: a.bs]
            loss = (ww * F.smooth_l1_loss(q, t, beta=8, reduction="none")).mean() / 10
            d = t[:, None] - t[None]
            r = q[:, None] - q[None]
            k = d >= 10
            if k.any():
                loss = loss + 0.5 * F.softplus(-r[k] / 8).mean()  # pair order
            z = a.bs
            for n, th, g in H:
                loss = loss + 0.3 * F.relu(g * (th - p[z : z + n])).mean() / 10
                z += n
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sch.step()
    return net


t0 = time.time()
P = np.full(len(m), np.nan)
C = np.zeros(len(m))
PS = np.zeros(len(m))
H = np.flatnonzero((K == "human") & m.expert.notna())
if a.full:
    n = train([], a.seed)
    torch.save(n.state_dict(), a.out + ".pt")
    print("saved", a.out)
    raise SystemExit
U = np.array(sorted(set(S[K != "human"])))
rs = np.random.default_rng(1)
uf = dict(zip(rs.permutation(U), np.arange(len(U)) % 5))
gt = [s for s in sorted(set(S)) if "-" in s]
uf.update({s: i % 5 for i, s in enumerate(sorted(gt, key=lambda s: (("Tenor" in s or "Bass" in s), s)))})
for f, (_, ts) in enumerate(GroupKFold(5, shuffle=True, random_state=0).split(H, groups=S[H])):
    if f >= a.folds:
        break
    o = set(S[H[ts]]) | {s for s, v in uf.items() if v == f}
    n = train(o, a.seed * 10 + f)
    i = np.flatnonzero(
        np.array([s in o for s in S]) & ((K != "human") | m.expert.notna().values)
        | np.array([k.startswith("demo") for k in K])
    )
    if a.smoke:
        i = i[:64]
    q = predict(n, i)
    PS[i] += q
    C[i] += 1
    print(f, round(time.time() - t0), "s", flush=True)
P = np.where(C > 0, PS / np.maximum(C, 1), np.nan)
np.save(a.out + ".npy", P)
json.dump(vars(a), open(a.out + ".json", "w"))
