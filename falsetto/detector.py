"""Falsetto detector on frozen encoder features.

Features E: (n, 4, 2 * dim) - mean and std over time of hidden states 3, 5, 7, 9 of the ORIGINAL encoder.
Trained on JVS (normal vs falsetto speech, both sexes) and on our own windows: high-pitched windows the expert
scored 30-55 (positive) against windows scored 70 or higher (negative).
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold


def fit(jvs_e, jvs_falsetto, own_e, own_score, own_falsetto, own_voice, out):
    """own_falsetto: F0 >= 165 Hz and expert score 30-55. Writes the parameters used by model.FullModel."""
    base = np.concatenate([jvs_e, own_e]).astype(np.float32)
    n_jvs, good = len(jvs_e), own_score >= 70
    mu, sd, pm, pc, parts = [], [], [], [], []
    for layer in range(base.shape[1]):
        x = base[:, layer]
        m, s = x.mean(0), x.std(0) + 1e-3
        pca = PCA(128, random_state=0).fit((x - m) / s)
        mu.append(m), sd.append(s), pm.append(pca.mean_), pc.append(pca.components_)
        parts.append(pca.transform((x - m) / s))
    z = np.concatenate(parts, 1)
    scale = z.std(0) + 1e-6
    z = z / scale / np.sqrt(z.shape[1])
    zj, zo = z[:n_jvs], z[n_jvs:]
    oof, weights = np.zeros(len(own_score)), []
    folds = GroupKFold(5, shuffle=True, random_state=0)
    for train, test in folds.split(own_score, own_score, own_voice):
        t = train[own_falsetto[train] | good[train]]
        pos = own_falsetto[t]
        w = np.where(pos, good[t].sum() / max(1, pos.sum()), 1.0)
        clf = LogisticRegression(C=0.1, max_iter=500).fit(
            np.r_[zo[t], zj], np.r_[pos, jvs_falsetto].astype(int), sample_weight=np.r_[w, np.ones(n_jvs)])
        oof[test] = clf.decision_function(zo[test])
        weights.append(np.r_[clf.coef_[0], clf.intercept_])
    # The rule starts half-way between the median and the 90th percentile of good voices (out of fold).
    np.savez(out, mu=mu, sd=sd, pm=pm, pc=pc, s=scale, w=np.mean(weights, 0),
             t=np.quantile(oof[good], 0.9), c=np.median(oof[good]))
    return oof
