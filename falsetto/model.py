"""Scale network + falsetto detector, and their export as one ONNX graph.

    python model.py --net final.pt --detector detector.npz --out falsetto [--uint8]

Input: 5 s of 16 kHz mono audio, shape (1, 80000). Output: score 0..100, raw network score, detector value.
"""
import argparse
import copy

import numpy as np
import torch
import torch.nn as nn

HUB = "utter-project/mHuBERT-147"
DETECTOR_LAYERS = (3, 5, 7, 9)
CEILING = 45  # a confident falsetto window is pulled towards this score


class ScaleNet(nn.Module):
    """HuBERT-like encoder -> learned layer mix -> attentive mean/std pooling -> linear score.

    The output is linear on purpose: a sigmoid compressed the top of the scale."""

    def __init__(self, hub=HUB, trainable_layers=6):
        super().__init__()
        from transformers import AutoModel

        self.bb = AutoModel.from_pretrained(hub, layerdrop=0.0)
        dim, n_states = self.bb.config.hidden_size, self.bb.config.num_hidden_layers + 1
        self.mix = nn.Parameter(torch.zeros(n_states))
        self.att = nn.Sequential(nn.Linear(dim, 128), nn.Tanh(), nn.Linear(128, 1))
        self.emb = nn.Sequential(nn.LayerNorm(2 * dim), nn.Linear(2 * dim, 256), nn.GELU(), nn.Dropout(0.1))
        self.out = nn.Linear(256, 1)
        for p in self.bb.parameters():
            p.requires_grad = False
        for layer in self.bb.encoder.layers[-trainable_layers:]:
            for p in layer.parameters():
                p.requires_grad = True

    def states(self, wave):
        x = (wave - wave.mean(1, keepdim=True)) / (wave.std(1, keepdim=True) + 1e-7)
        return self.bb(x, output_hidden_states=True).hidden_states

    def head(self, states):
        h = (torch.stack(states) * torch.softmax(self.mix, 0)[:, None, None, None]).sum(0)
        w = torch.softmax(self.att(h), 1)
        mu = (w * h).sum(1)
        sd = ((w * (h - mu[:, None]) ** 2).sum(1) + 1e-6).sqrt()
        return self.out(self.emb(torch.cat([mu, sd], -1))).squeeze(-1) * 25 + 50

    def forward(self, wave):
        return self.head(self.states(wave))


class FullModel(nn.Module):
    """Score with the falsetto rule. Encoder layers 1-6 are frozen in training, so the detector shares them;
    its layers 7-9 come from the original encoder."""

    def __init__(self, net, original_layers, detector):
        super().__init__()
        self.net, self.extra = net, original_layers
        for k in ("mu", "sd", "pm", "pc", "s", "w"):
            self.register_buffer("d_" + k, torch.tensor(np.asarray(detector[k]), dtype=torch.float32))
        self.t, self.c = float(detector["t"]), float(detector["c"])

    def detect(self, states):
        parts = []
        for i, layer in enumerate(DETECTOR_LAYERS):
            h = states[layer]
            m = h.mean(1, keepdim=True)
            sd = ((h - m) ** 2).sum(1).div(h.shape[1] - 1).sqrt()
            e = torch.cat([m[:, 0], sd], -1)
            parts.append(((e - self.d_mu[i]) / self.d_sd[i] - self.d_pm[i]) @ self.d_pc[i].T)
        v = torch.cat(parts, 1) / self.d_s
        return v / v.shape[1] ** 0.5 @ self.d_w[:-1] + self.d_w[-1]

    def forward(self, wave):
        states = self.net.states(wave)
        raw = self.net.head(states).clamp(0, 100)
        original = {3: states[3], 5: states[5]}
        h = states[6]
        for i, layer in enumerate(self.extra):
            h = layer(h)
            h = h[0] if isinstance(h, tuple) else h
            original[7 + i] = h
        d = self.detect(original)
        strength = ((d - self.c) / (self.t - self.c) - 0.5).clamp(0, 1)
        return (raw - strength * torch.relu(raw - CEILING)).clamp(0, 100), raw, d


def load(net_path, detector_path, hub=HUB):
    net = ScaleNet(hub)
    original = copy.deepcopy(net.bb.encoder.layers[6:9])
    net.load_state_dict(torch.load(net_path, map_location="cpu"))
    return FullModel(net, original, np.load(detector_path)).eval()


def export(model, out, uint8):
    for layer in [*model.net.bb.encoder.layers, *model.extra]:
        if hasattr(layer.attention, "config"):
            layer.attention.config._attn_implementation = "eager"
    with torch.inference_mode():
        torch.onnx.export(model, (torch.randn(1, 80000) * 0.1,), out + "_fp32.onnx", opset_version=17, dynamo=False,
                          input_names=["wave"], output_names=["score", "raw", "det"])
    if uint8:
        import onnx
        from onnxruntime.quantization import QuantType, quantize_dynamic

        # Only the encoder is quantized; the small heads stay in float.
        ops = ("MatMul", "Gemm")
        keep = [n.name for n in onnx.load(out + "_fp32.onnx").graph.node
                if n.op_type in ops and "/bb/" not in n.name and "/extra" not in n.name]
        quantize_dynamic(out + "_fp32.onnx", out + "_uint8.onnx", op_types_to_quantize=list(ops),
                         weight_type=QuantType.QUInt8, nodes_to_exclude=keep)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--net", required=True)
    a.add_argument("--detector", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--uint8", action="store_true")
    a = a.parse_args()
    export(load(a.net, a.detector), a.out, a.uint8)
