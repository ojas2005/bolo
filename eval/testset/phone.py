"""Offline 16 kHz → 8 kHz G.711 mu-law → 16 kHz telephone path."""

import numpy as np
from livekit import rtc
from numpy.typing import NDArray


def mulaw_encode(pcm: NDArray[np.int16]) -> NDArray[np.uint8]:
    """Encode signed PCM with G.711's bias, segments and complemented wire bits."""
    samples = pcm.astype(np.int32)
    magnitude = np.minimum(np.abs(samples), 32635) + 132
    exponent = np.floor(np.log2(magnitude)).astype(np.int32) - 7
    mantissa = (magnitude >> (exponent + 3)) & 15
    return (~((samples < 0) * 128 | exponent << 4 | mantissa)).astype(np.uint8)


def mulaw_decode(encoded: NDArray[np.uint8]) -> NDArray[np.int16]:
    """Decode G.711 mu-law bytes back to signed PCM."""
    code = (~encoded).astype(np.int32)
    magnitude = (((code & 15) * 8 + 132) << ((code >> 4) & 7)) - 132
    return np.where(code & 128, -magnitude, magnitude).astype(np.int16)


def _resample(pcm: NDArray[np.int16], source: int, target: int) -> NDArray[np.int16]:
    # Sox supplies the anti-alias low-pass filter and compensates filter delay on flush.
    resampler = rtc.AudioResampler(source, target, quality=rtc.AudioResamplerQuality.HIGH)
    frames = resampler.push(bytearray(pcm.astype("<i2").tobytes())) + resampler.flush()
    return np.frombuffer(b"".join(bytes(frame.data) for frame in frames), dtype="<i2")


def phone_path(audio: NDArray[np.float32]) -> NDArray[np.float32]:
    """Band-limit and round-trip mono audio through an 8 kHz mu-law trunk.

    Input and output are 16 kHz float32 in [-1, 1]. Flush both resamplers and
    trim the possible extra sample from odd input lengths to preserve clip timing.
    """
    if audio.ndim != 1 or not np.all(np.isfinite(audio)) or np.any(np.abs(audio) > 1):
        raise ValueError("audio must be finite mono samples in [-1, 1]")
    if not audio.size:
        return np.empty(0, dtype=np.float32)
    pcm = np.clip(np.rint(audio * 32768), -32768, 32767).astype(np.int16)
    if len(pcm) % 2:
        pcm = np.pad(pcm, (0, 1))
    narrow = _resample(pcm, 16000, 8000)
    decoded = mulaw_decode(mulaw_encode(narrow))
    restored = _resample(decoded, 8000, 16000)
    return restored[: len(audio)].astype(np.float32) / np.float32(32768)
