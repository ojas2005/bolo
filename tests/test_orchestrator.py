import asyncio
import time
from collections.abc import AsyncGenerator, AsyncIterator, Sequence

from bolo.llm import ChatTurn, ToolRunner
from bolo.observability import STAGES, TurnTrace
from bolo.pipeline.orchestrator import AUDIO_QUEUE, FALLBACK, Conversation
from bolo.pipeline.stages import Transcript, VadEvent

FAIL = object()


class ScriptedVad:
    """b"S" frames are speech, anything else silence."""

    event_lag_ms = 0.0

    def __init__(self) -> None:
        self.speaking = False

    def push(self, frame: bytes) -> VadEvent | None:
        speech = frame == b"S"
        if speech != self.speaking:
            self.speaking = speech
            return "speech_start" if speech else "speech_end"
        return None


class FakeStt:
    """An interim after two speech frames; the final two frames after speech stops."""

    def __init__(self, utterances: list[str]) -> None:
        self.utterances = list(utterances)
        self.q: asyncio.Queue[Transcript | None] = asyncio.Queue()
        self.speech = self.silence = 0

    async def send(self, frame: bytes) -> None:
        if frame == b"S":
            self.speech, self.silence = self.speech + 1, 0
            if self.speech == 2:
                await self.q.put(Transcript(self.utterances[0], final=False))
        elif self.speech:
            self.silence += 1
            if self.silence == 2:
                await self.q.put(Transcript(self.utterances.pop(0), final=True))
                self.speech = 0

    async def results(self) -> AsyncIterator[Transcript]:
        while (t := await self.q.get()) is not None:
            yield t

    async def close(self) -> None:
        await self.q.put(None)


class FakeLlm:
    def __init__(self, replies: list[object], token_delay: float = 0.02) -> None:
        self.replies, self.delay = list(replies), token_delay
        self.histories: list[list[ChatTurn]] = []
        self.finished: list[float] = []
        self.warmed = False

    async def warm(self) -> None:
        self.warmed = True

    async def stream(
        self, system: str, history: Sequence[ChatTurn], tools: ToolRunner | None = None
    ) -> AsyncGenerator[str]:
        self.histories.append(list(history))
        reply = self.replies.pop(0)
        if reply is FAIL:
            raise RuntimeError("provider down")
        assert isinstance(reply, str)
        for token in reply.split(" "):
            await asyncio.sleep(self.delay)
            yield token + " "
        self.finished.append(time.perf_counter())


class FakeTts:
    def __init__(self) -> None:
        self.phrases: list[str] = []
        self.made = 0

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        self.phrases.append(text)
        for i in range(3):
            await asyncio.sleep(0.001)
            self.made += 1
            yield f"{text}#{i}".encode()


class FakeOut:
    def __init__(self, tts: FakeTts, delay: float = 0.0) -> None:
        self.tts, self.delay = tts, delay
        self.played: list[tuple[float, bytes]] = []
        self.max_ahead = 0  # chunks TTS has produced that haven't reached playout yet
        self.cleared_at: list[float] = []

    async def play(self, chunk: bytes) -> None:
        self.played.append((time.perf_counter(), chunk))
        self.max_ahead = max(self.max_ahead, self.tts.made - len(self.played))
        await asyncio.sleep(self.delay)

    async def clear(self) -> None:
        self.cleared_at.append(time.perf_counter())


class Sink:
    def __init__(self) -> None:
        self.traces: list[TurnTrace] = []

    async def record(self, trace: TurnTrace) -> None:
        self.traces.append(trace)


async def frames(script: str) -> AsyncIterator[bytes]:
    for ch in script:
        await asyncio.sleep(0.001)
        yield b"S" if ch == "S" else b"."


def conversation(
    llm: FakeLlm, stt: FakeStt, tts: FakeTts, out: FakeOut, **kw: object
) -> Conversation:
    kw.setdefault("notice", None)  # tests opt in to the consent notice (on by default)
    return Conversation(
        call_id="call-1", system="sys", llm=llm, vad=ScriptedVad(), stt=stt, tts=tts,
        audio_out=out, **kw,  # type: ignore[arg-type]
    )  # fmt: skip


async def test_speech_starts_before_the_llm_reply_finishes() -> None:
    reply = "Theek hai, do packet Amul Taaza. Aur kuch chahiye aapko aaj?"
    llm = FakeLlm([reply])
    stt = FakeStt(["do packet amul taaza"])
    tts, sink, turns = FakeTts(), Sink(), []
    out = FakeOut(tts)
    convo = conversation(
        llm, stt, tts, out, greeting="Namaste, Sharma Kirana Store.", sink=sink,
        on_caller_turn=lambda: turns.append(1),
    )  # fmt: skip
    await convo.run(frames("...SSSSSS....."))

    greeting_chunks = 6  # the chunker splits the greeting at its comma: 2 phrases x 3 chunks
    first_reply_audio = out.played[greeting_chunks][0]
    assert first_reply_audio < llm.finished[0], "agent should speak while the LLM still streams"
    assert tts.phrases[:3] == ["Namaste,", "Sharma Kirana Store.", "Theek hai,"]
    assert convo.history == [
        {"role": "assistant", "content": "Namaste, Sharma Kirana Store."},
        {"role": "user", "content": "do packet amul taaza"},
        {"role": "assistant", "content": reply},
    ]  # fmt: skip
    assert llm.histories[0][-1] == {"role": "user", "content": "do packet amul taaza"}
    assert turns == [1]

    (trace,) = sink.traces
    marks = trace.marks_ms()
    assert set(marks) == set(STAGES)
    order = ["speech_end", "end_of_turn", "llm_first_token", "first_phrase", "tts_first_audio",
             "playout_start"]  # fmt: skip
    assert [marks[s] for s in order] == sorted(marks[s] for s in order)
    assert marks["stt_final"] <= marks["end_of_turn"]


async def test_amounts_reach_tts_as_speakable_rupees() -> None:
    tts = FakeTts()
    llm = FakeLlm(["Total Rs. 354 hai. Aur kuch?"], token_delay=0)
    await conversation(llm, FakeStt(["bas"]), tts, FakeOut(tts)).run(frames("SSS..."))
    assert tts.phrases == ["Total 354 rupaye hai.", "Aur kuch?"]


async def test_slow_playout_holds_tts_and_llm_back() -> None:
    long_reply = " ".join(f"shabd{i}," for i in range(60))  # 60 phrases, 180 audio chunks
    tts = FakeTts()
    out = FakeOut(tts, delay=0.002)
    llm = FakeLlm([long_reply], token_delay=0)
    await conversation(llm, FakeStt(["kuch bhi"]), tts, out).run(frames("SSS..."))
    assert len(out.played) == 180
    # Bounded queue: TTS never runs more than the audio queue (plus the chunks in hand) ahead.
    assert out.max_ahead <= AUDIO_QUEUE + 2
    # The LLM stream was consumed at playout pace, not all at once up front.
    assert llm.finished[0] > out.played[100][0]


async def test_llm_failure_speaks_the_fallback_and_the_call_goes_on() -> None:
    tts, sink = FakeTts(), Sink()
    llm = FakeLlm([FAIL, "Haan ji, bataiye."], token_delay=0)
    stt = FakeStt(["hello", "do packet doodh"])
    convo = conversation(llm, stt, tts, FakeOut(tts), sink=sink)
    await convo.run(frames("SSS....SSS...."))
    assert tts.phrases == ["Maaf kijiye,", "ek baar phir boliye?", "Haan ji,", "bataiye."]
    assert [m["content"] for m in convo.history if m["role"] == "assistant"] == [
        FALLBACK, "Haan ji, bataiye.",
    ]  # fmt: skip
    assert [t.turn_no for t in sink.traces] == [1, 2]


async def test_no_turn_without_a_final_transcript() -> None:
    class SilentStt(FakeStt):
        async def send(self, frame: bytes) -> None:  # hears nothing usable
            pass

    tts = FakeTts()
    llm = FakeLlm([])
    convo = conversation(llm, SilentStt([]), tts, FakeOut(tts))
    await convo.run(frames("SSS...."))
    assert convo.history == [] and llm.histories == []


async def test_cancelling_a_reply_closes_the_llm_stream_at_once() -> None:
    class ClosingLlm(FakeLlm):
        closed = False

        async def stream(
            self, system: str, history: Sequence[ChatTurn], tools: ToolRunner | None = None
        ) -> AsyncGenerator[str]:
            try:
                for i in range(1000):
                    yield f"shabd{i}, "
            finally:
                ClosingLlm.closed = True

    class SlowOut(FakeOut):
        mid_reply = asyncio.Event()

        async def play(self, chunk: bytes) -> None:
            await super().play(chunk)
            if len(self.played) == 5:
                self.mid_reply.set()

    tts = FakeTts()
    out = SlowOut(tts, delay=0.01)  # slow playout: the chunker ends up blocked on a full queue
    convo = conversation(ClosingLlm([]), FakeStt(["kuch"]), tts, out)
    call = asyncio.create_task(convo.run(frames("SSS...")))
    await out.mid_reply.wait()
    call.cancel()  # hang-up or barge-in mid-reply
    await asyncio.gather(call, return_exceptions=True)
    assert ClosingLlm.closed, "the provider stream must close now, not at garbage collection"


async def test_trace_speech_end_counts_from_when_the_caller_really_stopped() -> None:
    class LaggyVad(ScriptedVad):
        event_lag_ms = 200.0  # e.g. Silero's minimum silence before it reports speech_end

    tts, sink = FakeTts(), Sink()
    convo = conversation(FakeLlm(["Haan ji."], token_delay=0), FakeStt(["bas"]), tts,
                         FakeOut(tts), sink=sink)  # fmt: skip
    convo.vad = LaggyVad()
    await convo.run(frames("SSS..."))
    marks = sink.traces[0].marks_ms()
    assert marks["end_of_turn"] >= 200  # end of turn is measured from the backdated speech end
