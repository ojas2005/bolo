import json
import time
import wave
from pathlib import Path

import pytest

from bolo.pipeline.stages import Vad
from bolo.pipeline.vad import SileroVad

DATA = Path(__file__).parent / "data" / "vad"
LABELS = json.loads((DATA / "labels.json").read_text())["speech_seconds"]
FRAME = 640  # 20 ms of 16 kHz 16-bit mono


def events(clip: str, vad: SileroVad | None = None) -> list[tuple[str, float]]:
    with wave.open(str(DATA / f"{clip}.wav")) as w:
        pcm = w.readframes(w.getnframes())
    detector: Vad = vad or SileroVad()
    out = []
    for i in range(0, len(pcm) - FRAME + 1, FRAME):
        if event := detector.push(pcm[i : i + FRAME]):
            out.append((event, (i + FRAME) / 32000))
    return out


@pytest.mark.parametrize("clip", ["clean", "noisy_20db"])
def test_speech_start_and_stop_match_the_labels(clip: str) -> None:
    got = events(clip)
    assert [e for e, _ in got] == ["speech_start", "speech_end"] * len(LABELS)
    for (start_label, end_label), (_, start), (_, end) in zip(
        LABELS, got[::2], got[1::2], strict=True
    ):
        assert 0 <= start - start_label <= 0.15, (clip, start_label, start)
        # 200 ms of required silence, then up to ~150 ms of window rounding and model tail.
        assert 0.2 <= end - end_label <= 0.35, (clip, end_label, end)


def test_longer_min_silence_ends_speech_later() -> None:
    quick = [t for e, t in events("clean") if e == "speech_end"]
    patient = [t for e, t in events("clean", SileroVad(min_silence_ms=500)) if e == "speech_end"]
    assert all(0.25 <= p - q <= 0.35 for p, q in zip(patient, quick, strict=True))


def test_a_stricter_threshold_never_starts_speech_earlier() -> None:
    default = [t for e, t in events("noisy_20db") if e == "speech_start"]
    strict = [t for e, t in events("noisy_20db", SileroVad(threshold=0.9)) if e == "speech_start"]
    assert len(strict) == len(default)
    assert all(s >= d for s, d in zip(strict, default, strict=True))


def test_silence_and_odd_frames() -> None:
    vad = SileroVad()
    assert all(vad.push(b"\x00" * FRAME) is None for _ in range(100))
    assert vad.push(b"\x00" * 2) is None  # a partial frame just waits for a full window
    with pytest.raises(ValueError):
        vad.push(b"\x00")
    with pytest.raises(ValueError):
        SileroVad(threshold=1.5)


def test_runs_faster_than_real_time_by_a_wide_margin() -> None:
    start = time.perf_counter()
    events("noisy_20db")  # 9.3 s of audio
    assert time.perf_counter() - start < 1.0
