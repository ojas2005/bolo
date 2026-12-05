import asyncio
from collections.abc import AsyncIterator

from bolo.observability import TurnTrace
from bolo.pipeline.fillers import DEFAULT_FILLERS, FillerCache
from tests.test_orchestrator import FakeLlm, FakeOut, FakeStt, FakeTts, Sink, conversation, frames


def clip(text: str) -> list[bytes]:
    return [f"{text}#{i}".encode() for i in range(3)]


async def test_cache_synthesises_once_and_rotates() -> None:
    tts = FakeTts()
    cache = await FillerCache.build(tts)
    for _ in range(2):
        for text in DEFAULT_FILLERS:
            assert list(cache.next()) == clip(text)
    assert tts.phrases == list(DEFAULT_FILLERS)
    assert tts.made == 12


async def test_cache_accepts_custom_fillers() -> None:
    tts = FakeTts()
    cache = await FillerCache.build(tts, texts=("Ji.", "Dekhiye."))
    assert [list(cache.next()) for _ in range(3)] == [clip("Ji."), clip("Dekhiye."), clip("Ji.")]
    assert tts.phrases == ["Ji.", "Dekhiye."]


async def test_slow_reply_plays_filler_without_history_or_playout_mark() -> None:
    tts, sink = FakeTts(), Sink()
    cache = await FillerCache.build(tts)
    out = FakeOut(tts)
    convo = conversation(
        FakeLlm(["Jawab."], token_delay=0.15), FakeStt(["sawaal"]), tts, out,
        fillers=cache, filler_after=0.05, sink=sink,
    )  # fmt: skip
    await convo.run(frames("SSS..."))

    assert [chunk for _, chunk in out.played] == clip("Haan ji.") + clip("Jawab.")
    assert convo.history == [
        {"role": "user", "content": "sawaal"},
        {"role": "assistant", "content": "Jawab."},
    ]
    marks = sink.traces[0].marks_ms()
    assert marks["playout_start"] >= marks["tts_first_audio"] > marks["end_of_turn"] + 100
    assert tts.phrases == [*DEFAULT_FILLERS, "Jawab."]


async def test_slow_replies_skip_alternate_fillers_and_fast_reply_resets() -> None:
    class TurnSink(Sink):
        def __init__(self) -> None:
            super().__init__()
            self.done: asyncio.Queue[TurnTrace] = asyncio.Queue()

        async def record(self, trace: TurnTrace) -> None:
            await super().record(trace)
            await self.done.put(trace)

    tts, sink = FakeTts(), TurnSink()
    cache = await FillerCache.build(tts)
    out = FakeOut(tts)
    replies = ["Pehla.", "Doosra.", "Teesra.", "Tez.", "Aakhri."]
    llm = FakeLlm(list(replies))
    convo = conversation(
        llm, FakeStt(["sawaal"] * 5), tts, out, fillers=cache, filler_after=0.05, sink=sink,
    )  # fmt: skip
    played_by_turn: list[list[bytes]] = []

    async def caller() -> AsyncIterator[bytes]:
        for delay in (0.15, 0.15, 0.15, 0.001, 0.15):
            llm.delay = delay
            start = len(out.played)
            async for frame in frames("SSS..."):
                yield frame
            await sink.done.get()
            played_by_turn.append([chunk for _, chunk in out.played[start:]])

    async with asyncio.timeout(3):
        await convo.run(caller())
    assert played_by_turn == [
        clip("Haan ji.") + clip("Pehla."),
        clip("Doosra."),
        clip("Ek second.") + clip("Teesra."),
        clip("Tez."),
        clip("Achha.") + clip("Aakhri."),
    ]
    assert [m["content"] for m in convo.history if m["role"] == "assistant"] == replies


async def test_fast_reply_has_no_filler_even_when_playout_is_slow() -> None:
    tts = FakeTts()
    cache = await FillerCache.build(tts)
    out = FakeOut(tts, delay=0.04)
    convo = conversation(
        FakeLlm(["Jawab."], token_delay=0.001), FakeStt(["sawaal"]), tts, out,
        fillers=cache, filler_after=0.05,
    )  # fmt: skip
    await convo.run(frames("SSS..."))
    assert [chunk for _, chunk in out.played] == clip("Jawab.")
    assert list(cache.next()) == clip("Haan ji.")


async def test_slow_greeting_never_plays_a_filler() -> None:
    class SlowGreeting(FakeTts):
        async def synthesize(self, text: str) -> AsyncIterator[bytes]:
            if text == "Namaste.":
                await asyncio.sleep(0.15)
            async for audio in super().synthesize(text):
                yield audio

    tts = SlowGreeting()
    cache = await FillerCache.build(tts)
    out = FakeOut(tts)
    convo = conversation(
        FakeLlm([]), FakeStt([]), tts, out,
        fillers=cache, filler_after=0.05, greeting="Namaste.",
    )  # fmt: skip
    await convo.run(frames("..."))
    assert [chunk for _, chunk in out.played] == clip("Namaste.")


class GatedOut(FakeOut):
    def __init__(self, tts: FakeTts) -> None:
        super().__init__(tts)
        self.filler_started = asyncio.Event()
        self.release = asyncio.Event()

    async def play(self, chunk: bytes) -> None:
        await super().play(chunk)
        if chunk == clip("Haan ji.")[0]:
            self.filler_started.set()
            await self.release.wait()


async def test_reply_audio_waits_for_every_filler_chunk() -> None:
    class ReadyTts(FakeTts):
        def __init__(self) -> None:
            super().__init__()
            self.reply_ready = asyncio.Event()

        async def synthesize(self, text: str) -> AsyncIterator[bytes]:
            async for audio in super().synthesize(text):
                yield audio
            if text == "Jawab.":
                self.reply_ready.set()

    tts = ReadyTts()
    cache = await FillerCache.build(tts)
    out = GatedOut(tts)
    convo = conversation(
        FakeLlm(["Jawab."], token_delay=0.15), FakeStt(["sawaal"]), tts, out,
        fillers=cache, filler_after=0.05,
    )  # fmt: skip
    async with asyncio.timeout(2), asyncio.TaskGroup() as tg:
        tg.create_task(convo.run(frames("SSS...")))
        await out.filler_started.wait()
        await tts.reply_ready.wait()
        assert [chunk for _, chunk in out.played] == clip("Haan ji.")[:1]
        out.release.set()
    assert [chunk for _, chunk in out.played] == clip("Haan ji.") + clip("Jawab.")


async def test_barge_in_during_filler_clears_and_stops_all_audio() -> None:
    tts, sink = FakeTts(), Sink()
    cache = await FillerCache.build(tts)
    out = GatedOut(tts)
    convo = conversation(
        FakeLlm(["Jawab."], token_delay=0.15), FakeStt(["sawaal", "ruko ek minute"]),
        tts, out, fillers=cache, filler_after=0.05, sink=sink,
    )  # fmt: skip

    async def caller() -> AsyncIterator[bytes]:
        async for frame in frames("SSS..."):
            yield frame
        await out.filler_started.wait()
        # Interrupt, then hang up without a second final transcript/reply.
        async for frame in frames("S" * 20):
            yield frame

    async with asyncio.timeout(2):
        await convo.run(caller())
    (cleared,) = out.cleared_at
    assert [chunk for _, chunk in out.played] == clip("Haan ji.")[:1]
    assert all(at <= cleared for at, _ in out.played)
    assert sink.traces[0].interrupted
    assert "playout_start" not in sink.traces[0].marks_ms()
    assert convo.history[-1] == {"role": "assistant", "content": "..."}


async def test_empty_cache_is_rejected_at_build_time() -> None:
    import pytest

    with pytest.raises(ValueError):
        await FillerCache.build(FakeTts(), texts=())
