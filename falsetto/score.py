"""Score a recording: python score.py falsetto-20261223_fp32.onnx voice.wav

Windows as in the bot: consecutive 5 s, the last one is kept if it has at least 3 s of sound data.
The bot also skips windows without a voice (silero VAD + YAMNet). This script only skips silence,
so noise or music will still get a meaningless number.
"""
import sys
from math import gcd

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly

SR, WINDOW = 16000, 80000


def windows(path):
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(1)
    if sr != SR:
        g = gcd(SR, sr)
        audio = resample_poly(audio, SR // g, sr // g).astype(np.float32)
    for start in range(0, len(audio), WINDOW):
        w = audio[start : start + WINDOW]
        if len(w) < 3 * SR:
            break
        w = np.pad(w, (0, WINDOW - len(w)))
        yield start / SR, w / np.abs(w).max() if np.abs(w).mean() >= 1e-4 else None


if __name__ == "__main__":
    session = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"])
    scores = []
    for start, w in windows(sys.argv[2]):
        if w is None:
            print(f"{start:5.0f} s  silence")
            continue
        score = float(session.run(["score"], {"wave": w[None]})[0].reshape(-1)[0])
        scores.append(score)
        print(f"{start:5.0f} s  {score:5.1f}")
    print(f"mean     {np.mean(scores):5.1f}" if scores else "need at least 3 s of voice")
