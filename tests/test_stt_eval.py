import asyncio
from pathlib import Path

import httpx
import numpy as np
import pytest
from groq import AsyncGroq

from bolo.pipeline.stages import VadEvent
from eval import stt_eval
from eval.testset.common import Clip, write_audio


class EndpointVad:
    event_lag_ms = 400.0

    def __init__(self) -> None:
        self.frames = 0
        self.speaking = False
        self.last_end: float | None = None

    def push(self, frame: bytes) -> VadEvent | None:
        assert len(frame) == 640
        self.frames += 1
        if self.frames == 1:
            self.speaking = True
            return "speech_start"
        if self.frames == 24:
            self.speaking = False
            self.last_end = 0.08
            return "speech_end"
        return None


async def test_realtime_frames_trailing_silence_and_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "clip.wav"
    write_audio(path, np.full(1280, 0.1))
    clip: Clip = {
        "path": path.name,
        "utterance_id": "U01",
        "condition": "quiet",
        "voice": "test",
        "duration": 0.08,
        "speech_end_seconds": 0.08,
    }
    vad = EndpointVad()
    monkeypatch.setattr(stt_eval, "TimedVad", lambda: vad)
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/audio/transcriptions")
        assert b"whisper-large-v3-turbo" in request.content
        requests.append(request)
        return httpx.Response(200, json={"text": "do packet Amul"})

    async with AsyncGroq(
        api_key="offline-test",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    ) as client:
        start = asyncio.get_running_loop().time()
        transcript, latency, endpoint = await stt_eval.transcribe(client, path, clip)
    assert transcript == "do packet Amul"
    assert len(requests) == 1
    assert vad.frames == 64  # four speech frames + 60 silence frames
    assert asyncio.get_running_loop().time() - start >= 1.28
    assert latency >= 400
    assert endpoint == "synthetic_source_endpoint"


async def test_no_vad_endpoint_is_not_force_flushed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class SilentVad(EndpointVad):
        def push(self, frame: bytes) -> VadEvent | None:
            return None

    path = tmp_path / "silent.wav"
    write_audio(path, np.zeros(320))
    monkeypatch.setattr(stt_eval, "TimedVad", SilentVad)
    clip: Clip = {
        "path": path.name,
        "utterance_id": "U01",
        "condition": "quiet",
        "voice": "test",
        "duration": 0.02,
    }

    def reject(request: httpx.Request) -> httpx.Response:
        pytest.fail("silent clip must not contact Groq")

    async with AsyncGroq(
        api_key="offline-test",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(reject)),
    ) as client:
        with pytest.raises(ValueError, match="not force-flushed"):
            await stt_eval.transcribe(client, path, clip)


def test_summary_weights_accuracy_and_excludes_failed_latencies() -> None:
    rows = [
        stt_eval.Result(
            "a.wav",
            "U01",
            "quiet",
            "test",
            "a b c",
            "a b",
            1,
            3,
            1 / 3,
            1,
            2,
            0.5,
            400,
            "vad_estimate",
            None,
        ),
        stt_eval.Result(
            "b.wav",
            "U02",
            "quiet",
            "test",
            "a",
            "",
            1,
            1,
            1,
            0,
            1,
            0,
            None,
            None,
            "TimeoutError",
        ),
    ]
    summary = stt_eval.summarize(rows)
    assert summary["quiet"] == {
        "clips": 2,
        "failures": 1,
        "wer": 0.5,
        "wer_per_clip": {"p50": pytest.approx(2 / 3), "p90": pytest.approx(14 / 15)},
        "product_accuracy": pytest.approx(1 / 3),
        "product_accuracy_per_clip": {"p50": 0.25, "p90": 0.45},
        "latency_ms": {"p50": 400, "p90": 400},
        "latency_samples": 1,
    }


def test_wer_ignores_spelling_choices_but_not_recognition_errors() -> None:
    # Seen on the synthetic set: a correct transcript scored 33% WER on spelling alone.
    ref = "do packet Amul Taaza paanch sau ml wale dena"
    assert stt_eval.wer(ref, "do packet Amul Taza 500 ml wale dena.") == 0
    assert stt_eval.wer("ek kilo Aashirvaad atta", "1 kg Ashirvad atta") == 0
    assert stt_eval.wer("dhai sau gram", "250g") == 0
    assert stt_eval.wer(ref, "do packet Amul Gold 500 ml wale dena") == 1 / 8  # wrong brand
    assert stt_eval.wer("chhe wale", "छह wale") == 1 / 2  # Hindi script stays an error


def test_the_bakeoff_report_rescores_saved_transcripts() -> None:
    from eval.stt_report import score

    # Saved before the WER folding: stored errors are stale, the transcript is not.
    clips = [
        {"condition": "quiet", "utterance_id": "U01", "error": None, "latency_ms": 400.0,
         "reference": "do packet Amul Taaza paanch sau ml wale dena", "word_errors": 3,
         "transcript": "do packet Amul Taza 500 ml wale dena"},
        {"condition": "noisy", "utterance_id": "U01", "error": "timeout", "latency_ms": None,
         "reference": "do packet Amul Taaza paanch sau ml wale dena", "transcript": ""},
    ]  # fmt: skip
    quiet = score(clips, "quiet")  # type: ignore[arg-type]
    assert quiet["wer"] == 0 and quiet["products"] == 1 and quiet["p50"] == 400
    noisy = score(clips, "noisy")  # type: ignore[arg-type]
    assert noisy["wer"] == 1 and noisy["failures"] == 1 and noisy["p50"] is None
