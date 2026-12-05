"""Builds tests/data/vad/*.wav and labels.json from macOS `say` clips (run on macOS only)."""

import json
import sys
import wave
from pathlib import Path

import numpy as np

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
SR = 16000


def load(name):
    with wave.open(str(src / f"{name}.wav")) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
    keep = np.flatnonzero(np.abs(x) > 0.01)  # trim the synthesiser's leading/trailing silence
    return x[keep[0] : keep[-1] + 1]


def silence(s):
    return np.zeros(int(s * SR), np.float32)


parts = [
    silence(0.8),
    load("hi"),
    silence(1.2),
    load("en"),
    silence(1.2),
    load("hi2"),
    silence(1.0),
]
labels, t, audio = [], 0.0, []
for i, p in enumerate(parts):
    if i % 2:  # speech
        labels.append([round(t, 3), round(t + len(p) / SR, 3)])
    audio.append(p)
    t += len(p) / SR
clean = np.concatenate(audio)
rng = np.random.default_rng(7)
speech_rms = float(np.sqrt(np.mean(np.concatenate(parts[1::2]) ** 2)))
noise = rng.normal(0, speech_rms / 10 ** (20 / 20), clean.shape).astype(np.float32)  # 20 dB SNR
for name, x in (("clean", clean), ("noisy_20db", np.clip(clean + noise, -1, 1))):
    with wave.open(str(out / f"{name}.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((x * 32767).astype("<i2").tobytes())
(out / "labels.json").write_text(
    json.dumps(
        {
            "sample_rate": SR,
            "speech_seconds": labels,
            "source": "macOS say: Lekha (hi_IN) and Rishi (en_IN); see README.md",
        },
        indent=1,
    )
)
print("labels:", labels, "duration:", round(len(clean) / SR, 2))
