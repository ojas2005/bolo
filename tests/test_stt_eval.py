import asyncio
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
from groq import AsyncGroq

from bolo.config import Settings
from bolo.pipeline.stages import VadEvent
from eval import stt_eval
from eval.testset.common import Clip, write_audio


class EndpointVad:
    event_lag_ms = 400.0

    def __init__(self) -> None:
        self.frames = 0
        self.speaking = False
        self.last_end: float | None = None
        self.received: list[bytes] = []

    def push(self, frame: bytes) -> VadEvent | None:
        assert len(frame) == 640
        self.received.append(frame)
        self.frames += 1
        if self.frames == 1:
            self.speaking = True
            return "speech_start"
        if self.frames == 24:
            self.speaking = False
            self.last_end = 0.08
            return "speech_end"
        return None


@pytest.mark.parametrize(
    "phone,denoise", [(False, False), (True, False), (False, True), (True, True)]
)
async def test_realtime_frames_trailing_silence_and_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phone: bool, denoise: bool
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
    phone_calls = []
    denoise_calls = []

    def phone_path(audio):
        assert audio.dtype == np.float32
        phone_calls.append(audio)
        return audio / 2

    class Denoiser:
        def __init__(self):
            assert denoise

        def process(self, frame):
            denoise_calls.append(frame)
            return bytes(value ^ 1 for value in frame)

    monkeypatch.setattr(stt_eval, "phone_path", phone_path)
    monkeypatch.setattr(stt_eval, "Denoiser", Denoiser)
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
        transcript, latency, endpoint = await stt_eval.transcribe(
            client, path, clip, phone=phone, denoise=denoise
        )
    assert transcript == "do packet Amul"
    assert len(requests) == 1
    assert vad.frames == 64  # four speech frames + 60 silence frames
    assert asyncio.get_running_loop().time() - start >= 1.28
    assert latency >= 400
    assert endpoint == "synthetic_source_endpoint"
    assert len(phone_calls) == int(phone)
    assert len(denoise_calls) == (64 if denoise else 0)
    audio = stt_eval.read_audio(path)
    expected = ((audio / 2 if phone else audio) * 32768).astype("<i2").tobytes()
    expected += bytes(640 * 60)
    if denoise:
        expected = bytes(value ^ 1 for value in expected)
    assert b"".join(vad.received) == expected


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


@pytest.mark.parametrize(
    "phone,denoise", [(False, False), (True, False), (False, True), (True, True)]
)
@pytest.mark.parametrize("failure", [False, True])
async def test_audio_flags_parse_route_and_persist(tmp_path, monkeypatch, phone, denoise, failure):
    flags = (["--phone"] if phone else []) + (["--denoise"] if denoise else [])
    args = stt_eval.argument_parser().parse_args(
        ["--provider", "sarvam", "--mode", "translit", "--keyterms", *flags]
    )
    assert (args.phone, args.denoise) == (phone, denoise)
    defaults = stt_eval.argument_parser().parse_args([])
    assert (defaults.provider, defaults.mode, defaults.keyterms) == ("groq", "translit", False)
    assert not defaults.phone and not defaults.denoise
    path = tmp_path / "clip.wav"
    write_audio(path, np.zeros(320))
    clip = dict(path=path.name, utterance_id="U01", condition="quiet", voice="test", duration=0.02)
    monkeypatch.setattr(stt_eval, "set_folder", lambda name: tmp_path)
    monkeypatch.setattr(stt_eval, "read_manifest", lambda folder: [clip])
    monkeypatch.setattr(stt_eval, "__file__", str(tmp_path / "stt_eval.py"))
    monkeypatch.setattr(
        stt_eval, "Settings", lambda: Settings(_env_file=None, sarvam_api_key="offline-test")
    )

    async def transcribe(client, audio_path, clip, **kwargs):
        assert client is None and audio_path == path
        assert kwargs["phone"] == phone and kwargs["denoise"] == denoise
        assert kwargs["mode"] == "translit" and kwargs["keyterms"]
        if failure:
            raise TimeoutError("not persisted")
        return "do packet Amul Taaza", 400, "vad_estimate"

    monkeypatch.setattr(stt_eval, "transcribe", transcribe)
    assert await stt_eval.main(args) == int(failure)
    suffix = ("_phone" if phone else "") + ("_denoise" if denoise else "")
    output = tmp_path / "results" / f"stt_synthetic_sarvam_translit_keyterms{suffix}.json"
    saved = json.loads(output.read_text())
    assert saved["complete"] and saved["planned_clips"] == 1
    assert saved["phone"] == phone and saved["denoise"] == denoise
    assert saved["clips"][0]["phone"] == phone and saved["clips"][0]["denoise"] == denoise
    assert saved["clips"][0]["error"] == ("TimeoutError" if failure else None)


@pytest.mark.parametrize(
    "base_suffix,base_label",
    [("", "Groq Whisper")]
    + [
        (f"_sarvam_{mode}" + suffix, f"Sarvam {mode}" + label)
        for suffix, label in (("", ""), ("_keyterms", " + keyterms"))
        for mode in ("transcribe", "codemix", "translit")
    ],
)
def test_report_distinguishes_audio_variants_and_legacy_runs(
    tmp_path, monkeypatch, base_suffix, base_label
):
    from eval import stt_report

    monkeypatch.setattr(stt_report, "RESULTS", tmp_path)
    monkeypatch.setattr(stt_report, "read_manifest", lambda folder: [{"path": "a.wav"}])
    clip = dict(
        path="a.wav",
        condition="quiet",
        utterance_id="U01",
        error=None,
        latency_ms=400,
        reference="Amul",
        transcript="Amul",
    )
    variants = [
        ("", ""),
        ("_phone", " + phone"),
        ("_denoise", " + denoise"),
        ("_phone_denoise", " + phone + denoise"),
    ]
    for suffix, _ in variants:
        (tmp_path / f"stt_synthetic{base_suffix}{suffix}.json").write_text(
            json.dumps({"clips": [clip]})
        )
    table = stt_report.table("synthetic")
    for _, label in variants:
        assert f"| {base_label}{label} | quiet | 1 |" in table
