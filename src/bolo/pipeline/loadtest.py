"""Offline, single-process load harness: real pipeline, modelled provider latencies."""

import asyncio
import json
import math
import random
import wave
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import onnxruntime as ort

from bolo.dialogue.prompt import CONSENT_NOTICE
from bolo.llm.base import ChatTurn, ToolRunner
from bolo.observability.trace import STAGES, TurnTrace, summarize
from bolo.pipeline.orchestrator import Conversation
from bolo.pipeline.stages import Transcript
from bolo.pipeline.vad import SAMPLE_RATE, SileroVad
from bolo.turns.end_of_turn import HinglishTurnDetector

DATA = Path(__file__).resolve().parents[3] / "tests" / "data" / "vad"
FRAME_SECONDS = 0.02
FRAME_BYTES = 640
TEXTS = ("Do packet doodh de do.", "Ek kilo atta bhi de do.", "Bas itna hi.")


async def _until(deadline: float) -> None:
    await asyncio.sleep(max(0, deadline - asyncio.get_running_loop().time()))


class ScriptedStt:
    def __init__(self, start: float, segments: list[tuple[float, float]], lag: float) -> None:
        self.start, self.segments, self.lag = start, segments, lag

    async def send(self, frame: bytes) -> None:
        pass  # Recognition is scripted from labels; audio still passes through the real VAD.

    async def results(self) -> AsyncIterator[Transcript]:
        events = sorted(
            (when, text, final)
            for (start, end), text in zip(self.segments, TEXTS, strict=False)
            for when, final in (((start + end) / 2, False), (end + self.lag, True))
        )
        for when, text, final in events:
            await _until(self.start + when)
            yield Transcript(text, final=final)

    async def close(self) -> None:
        pass  # results() drains scheduled finals, including any after the input ends.


class ModelledLlm:
    def __init__(self, ttft: float, tokens_per_second: float) -> None:
        self.ttft, self.tokens_per_second = ttft, tokens_per_second

    async def warm(self) -> None:
        pass

    async def stream(
        self, system: str, history: Sequence[ChatTurn], tools: ToolRunner | None = None
    ) -> AsyncGenerator[str]:
        start = asyncio.get_running_loop().time() + self.ttft
        for i, token in enumerate(("Theek ", "hai. ")):
            await _until(start + i / self.tokens_per_second)
            yield token


class ModelledTts:
    def __init__(self, first_audio: float) -> None:
        self.first_audio = first_audio

    async def synthesize(self, text: str) -> AsyncGenerator[bytes]:
        await asyncio.sleep(self.first_audio)
        # 560 ms per phrase, generated faster than playout. More than AUDIO_QUEUE's
        # 25 chunks forces the real bounded queue to backpressure this producer.
        for _ in range(28):
            yield bytes(FRAME_BYTES)


class RealtimeAudioOut:
    async def play(self, chunk: bytes) -> None:
        await asyncio.sleep(len(chunk) / (SAMPLE_RATE * 2))

    async def clear(self) -> None:
        pass  # No transport-side buffer: play() consumes the chunk itself.


@dataclass
class MemorySink:
    traces: list[TurnTrace] = field(default_factory=list)

    async def record(self, trace: TurnTrace) -> None:
        self.traces.append(trace)


@dataclass
class LoadResult:
    traces: list[TurnTrace]
    summary: list[dict[str, object]]
    lag_samples: list[float]  # milliseconds


def percentile(values: list[float], q: float) -> float:
    """Linearly interpolated percentile, like trace.summarize()."""
    ordered = sorted(values)
    k = (len(ordered) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


async def _frames(pcm: bytes, start: float) -> AsyncIterator[bytes]:
    for i in range(0, len(pcm), FRAME_BYTES):
        # Arrival is at the end of each 20 ms frame, with no cumulative sleep drift.
        await _until(start + (i // FRAME_BYTES + 1) * FRAME_SECONDS)
        yield pcm[i : i + FRAME_BYTES].ljust(FRAME_BYTES, b"\0")


async def _monitor(samples: list[float]) -> None:
    loop = asyncio.get_running_loop()
    while True:
        deadline = loop.time() + 0.01
        await _until(deadline)
        samples.append(max(0, loop.time() - deadline) * 1000)


async def run_load(
    calls: int,
    *,
    stt_final_lag: float = 0.05,
    ttft: float = 0.15,
    tokens_per_second: float = 50,
    tts_first_audio: float = 0.10,
    notice: bool = False,
    segments: int = 3,
    seed: int = 33,
) -> LoadResult:
    """Run concurrent calls in this event loop; latencies are seconds, lag samples ms.

    `segments=2` uses the first two labelled segments for CI. The default uses the
    whole clip. Session/model initialization is warmed outside the measurement;
    each call has its own VAD state, turn detector, providers and conversation.
    No settings, credentials, provider clients, database or network are used.
    """
    if calls < 1 or not 1 <= segments <= len(TEXTS):
        raise ValueError("calls must be positive and segments must be between 1 and 3")
    if any(not math.isfinite(n) or n < 0 for n in (stt_final_lag, ttft, tts_first_audio)):
        raise ValueError("latencies must be finite and nonnegative")
    if not math.isfinite(tokens_per_second) or tokens_per_second <= 0:
        raise ValueError("tokens_per_second must be finite and positive")
    labels = json.loads((DATA / "labels.json").read_text())["speech_seconds"]
    selected = [(float(start), float(end)) for start, end in labels[:segments]]
    with wave.open(str(DATA / "clean.wav")) as clip:
        if (clip.getframerate(), clip.getnchannels(), clip.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError("expected mono 16 kHz 16-bit PCM")
        count = clip.getnframes()
        if segments < len(labels):
            # Keep enough trailing silence for the real VAD's end event.
            count = math.ceil((selected[-1][1] + 0.3) / FRAME_SECONDS) * 320
        pcm = clip.readframes(count)
    ort.disable_telemetry_events()  # Keep telemetry-enabled runtime builds offline too.
    SileroVad().push(bytes(FRAME_BYTES * 2))  # Load the shared local ONNX session once.
    sink = MemorySink()
    lag: list[float] = []
    rng = random.Random(seed)

    async def call(n: int, offset: float) -> None:
        await asyncio.sleep(offset)
        start = asyncio.get_running_loop().time()
        conversation = Conversation(
            call_id=f"load-{n}",
            system="You are a Hinglish kirana assistant.",
            llm=ModelledLlm(ttft, tokens_per_second),
            vad=SileroVad(),
            stt=ScriptedStt(start, selected, stt_final_lag),
            tts=ModelledTts(tts_first_audio),
            audio_out=RealtimeAudioOut(),
            turn_detector=HinglishTurnDetector(),
            notice=CONSENT_NOTICE if notice else None,
            sink=sink,
        )
        await conversation.run(_frames(pcm, start))

    async with asyncio.TaskGroup() as tasks:
        monitor = tasks.create_task(_monitor(lag))
        workers = [tasks.create_task(call(n, rng.uniform(0, 0.08))) for n in range(calls)]
        try:
            await asyncio.gather(*workers)
        finally:
            monitor.cancel()
    # Conversation handles provider failures internally. Never report a pass from
    # missing/partial traces, which would silently remove slow or failed turns.
    for n in range(calls):
        traces = [t for t in sink.traces if t.call_id == f"load-{n}"]
        if sorted(t.turn_no for t in traces) != list(range(1, segments + 1)) or any(
            set(t.marks_ms()) != set(STAGES) or t.interrupted for t in traces
        ):
            raise RuntimeError(f"load-{n}: expected {segments} complete, uninterrupted turns")
    return LoadResult(sink.traces, summarize([t.marks_ms() for t in sink.traces]), lag)
