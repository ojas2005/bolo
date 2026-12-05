"""Silero VAD (v6, 16 kHz ONNX model) on ONNX Runtime, CPU. Implements stages.Vad.

The pipeline sends 20 ms frames (16 kHz mono 16-bit PCM); Silero runs on 32 ms windows of
512 samples plus the previous window's last 64 samples as context (without that context
its speech probability collapses to ~0.03). Hysteresis turns probabilities into events:
speech starts after `min_speech_ms` at or above `threshold`, and ends after
`min_silence_ms` below `threshold - 0.15`. `event_lag_ms` says how long before each event the
change really happened, so latency traces count from when the caller actually stopped.

Model: silero-vad 6.3 from PyPI (MIT, licence alongside in models/SILERO_LICENSE).
"""

import math
from functools import cache
from pathlib import Path

import numpy as np
import onnxruntime as ort

from bolo.pipeline.stages import VadEvent

MODEL = Path(__file__).parent / "models" / "silero_vad_16k_op15.onnx"
SAMPLE_RATE = 16_000
WINDOW = 512  # samples per model call: 32 ms
CONTEXT = 64
WINDOW_MS = WINDOW * 1000 / SAMPLE_RATE


@cache
def _session() -> ort.InferenceSession:
    # One session per process; run() is safe to share. One thread: many calls share a CPU.
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])


class SileroVad:
    def __init__(
        self, threshold: float = 0.5, min_speech_ms: float = 64, min_silence_ms: float = 100
    ) -> None:
        if not 0 < threshold < 1:
            raise ValueError("threshold must be between 0 and 1")
        self.threshold = threshold
        self.neg_threshold = max(threshold - 0.15, 0.01)
        self._speech_needed = max(1, math.ceil(min_speech_ms / WINDOW_MS))
        self._silence_needed = max(1, math.ceil(min_silence_ms / WINDOW_MS))
        self._state = np.zeros((2, 1, 128), np.float32)
        self._context = np.zeros((1, CONTEXT), np.float32)
        self._buffer = np.zeros(0, np.float32)
        self._sr = np.array(SAMPLE_RATE, np.int64)
        self.speaking = False
        self.event_lag_ms = 0.0
        self._run = 0  # consecutive windows pointing at the other state

    def push(self, frame: bytes) -> VadEvent | None:
        if len(frame) % 2:
            raise ValueError("frames are 16-bit PCM: an even number of bytes")
        samples = np.frombuffer(frame, "<i2").astype(np.float32) / 32768
        self._buffer = np.concatenate([self._buffer, samples])
        event: VadEvent | None = None
        while len(self._buffer) >= WINDOW:  # at most once per 20 ms frame
            window, self._buffer = self._buffer[:WINDOW], self._buffer[WINDOW:]
            event = self._update(self._probability(window)) or event
        return event

    def _probability(self, window: np.ndarray) -> float:
        x = np.concatenate([self._context, window[None, :]], axis=1)
        out, self._state = _session().run(None, {"input": x, "state": self._state, "sr": self._sr})
        self._context = x[:, -CONTEXT:]
        return float(out[0][0])

    def _update(self, p: float) -> VadEvent | None:
        flips = p < self.neg_threshold if self.speaking else p >= self.threshold
        self._run = self._run + 1 if flips else 0
        if self._run < (self._silence_needed if self.speaking else self._speech_needed):
            return None
        # The change began `run` windows ago, plus audio buffered after the last window.
        self.event_lag_ms = self._run * WINDOW_MS + len(self._buffer) * 1000 / SAMPLE_RATE
        self.speaking, self._run = not self.speaking, 0
        return "speech_start" if self.speaking else "speech_end"
