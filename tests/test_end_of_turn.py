import asyncio
from collections.abc import AsyncIterator, Sequence

import pytest

from bolo.llm import ChatTurn
from bolo.turns.end_of_turn import HinglishTurnDetector
from tests.test_orchestrator import FakeOut, FakeStt, FakeTts, Sink, conversation, frames
from tests.test_preempt import ControlledStt, TrackedLlm, utterance


@pytest.mark.parametrize(
    ("text", "complete"),
    [
        ("do packet", False),
        ("ek kilo atta aur", False),
        ("amul ya", False),
        ("uske liye phir", False),
        ("doodh ke", False),
        ("bread and", False),
        ("tea with", False),
        ("Nahi wait, atta paanch kilo kar do.", True),  # the PRD sample call
        ("atta bhej do", True),
        ("ek Amul Taaza de do", True),
        ("आटा भेज दो", True),
        ("chahiye 2", False),
        ("चाहिए २", False),
        ("chahiye 1.5", False),
        ("aadha kilo", False),
        ("ek darjan", False),
        ("दो पैकेट।", False),
        ("आटा और", False),
        ("दूध की", False),
        ("amul taaza, ", False),
        ('"दूध,"', False),
        ("doodh，", False),
        ("do packet amul taaza", True),
        ("ek kilo atta aur do maggi", True),
        ("दो पैकेट दूध।", True),
        ("आटा चाहिए।", True),
        ("kitne packet?", True),
        ("कितने पैकेट?", True),
        ("bas", True),
        ("do packet bas!", True),
        ("itna hi", True),
        ("theek hai", True),
        ("बस।", True),
        ("इतना ही।", True),
        ("ठीक है।", True),
        ("  DO   PACKET... ", False),
        ("", False),
    ],
)
async def test_hinglish_detector(text: str, complete: bool) -> None:
    probability = await HinglishTurnDetector().end_probability([], text)
    assert 0 <= probability <= 1
    assert (probability >= 0.5) is complete


@pytest.mark.parametrize(
    ("first", "second"), [("do packet", "amul taaza"), ("ek kilo atta aur", "do maggi")]
)
async def test_mid_sentence_pause_keeps_one_turn_and_trace(first: str, second: str) -> None:
    stt, tts, sink, llm = FakeStt([first, second]), FakeTts(), Sink(), TrackedLlm()
    turns: list[int] = []
    convo = conversation(
        llm, stt, tts, FakeOut(tts), sink=sink, incomplete_wait=0.35, preempt_after=0.01,
        on_caller_turn=lambda: turns.append(1),
    )  # fmt: skip

    async def caller() -> AsyncIterator[bytes]:
        async for frame in frames("SSS..."):
            yield frame
        await asyncio.sleep(0.08)
        assert llm.histories == [] and sink.traces == [] and turns == []
        trace = convo._trace
        assert trace is not None and "end_of_turn" not in trace.marks_ms()
        yield b"S"
        # Stay speaking past the original deadline: it must have been cancelled.
        await asyncio.sleep(0.4)
        assert llm.histories == [] and convo._trace is trace
        async for frame in frames("SS..."):
            yield frame
        await llm.started.wait()

    async with asyncio.timeout(2):
        await convo.run(caller())
    text = f"{first} {second}"
    assert [h[-1]["content"] for h in llm.histories] == [text]
    assert [h["content"] for h in convo.history if h["role"] == "user"] == [text]
    assert turns == [1]
    assert [trace.turn_no for trace in sink.traces] == [1]
    marks = sink.traces[0].marks_ms()
    assert marks["end_of_turn"] >= marks["stt_final"] >= 0


async def test_unfinished_turn_ends_after_continued_silence() -> None:
    stt, tts, sink, llm = FakeStt(["do packet"]), FakeTts(), Sink(), TrackedLlm()
    convo = conversation(
        llm, stt, tts, FakeOut(tts), sink=sink, incomplete_wait=0.3, preempt_after=0.01
    )

    async def caller() -> AsyncIterator[bytes]:
        async for frame in frames("SSS..."):
            yield frame
        await asyncio.sleep(0.08)
        assert llm.histories == []
        # No further audio frames are needed for the silence timer to expire.
        await llm.started.wait()

    async with asyncio.timeout(2):
        await convo.run(caller())
    assert [h[-1]["content"] for h in llm.histories] == ["do packet"]
    (trace,) = sink.traces
    assert trace.marks_ms()["end_of_turn"] >= 290


class BrokenDetector:
    async def end_probability(self, history: Sequence[ChatTurn], text: str) -> float:
        raise RuntimeError("detector unavailable")


@pytest.mark.parametrize("mode", ["complete", "disabled", "failure"])
async def test_complete_disabled_or_failed_detector_ends_immediately(
    mode: str, caplog: pytest.LogCaptureFixture
) -> None:
    text = "amul taaza" if mode == "complete" else "do packet"
    detector = {"complete": HinglishTurnDetector(), "disabled": None, "failure": BrokenDetector()}[
        mode
    ]
    tts, sink, llm = FakeTts(), Sink(), TrackedLlm()
    convo = conversation(
        llm, FakeStt([text]), tts, FakeOut(tts), sink=sink, turn_detector=detector,
        incomplete_wait=5, preempt_after=None,
    )  # fmt: skip

    async def caller() -> AsyncIterator[bytes]:
        async for frame in frames("SSS..."):
            yield frame
        await llm.started.wait()

    async with asyncio.timeout(1):
        await convo.run(caller())
    assert [h[-1]["content"] for h in llm.histories] == [text]
    assert sink.traces[0].marks_ms()["end_of_turn"] < 500
    if mode == "failure":
        assert "turn detector failed" in caplog.text


async def test_unfinished_interim_never_starts_preemptive_llm() -> None:
    stt, tts, llm = ControlledStt(), FakeTts(), TrackedLlm()
    convo = conversation(llm, stt, tts, FakeOut(tts), preempt_after=0.01, incomplete_wait=0.5)

    async def caller() -> AsyncIterator[bytes]:
        async for frame in utterance(stt, "do packet"):
            yield frame
        await asyncio.sleep(0.1)
        assert llm.histories == []
        await stt.transcript("do packet", final=True)
        await asyncio.sleep(0.1)
        assert llm.histories == []
        async for frame in utterance(stt, "amul taaza"):
            yield frame
        await llm.started.wait()
        assert llm.histories[0][-1]["content"] == "do packet amul taaza"
        await stt.transcript("amul taaza", final=True)
        await asyncio.sleep(0.05)

    async with asyncio.timeout(2):
        await convo.run(caller())
    assert len(llm.histories) == 1


async def test_async_detector_is_cancelled_on_resumed_speech() -> None:
    class SlowDetector:
        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.cancelled = asyncio.Event()

        async def end_probability(self, history: Sequence[ChatTurn], text: str) -> float:
            if text == "do packet":
                self.started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    self.cancelled.set()
            return 1.0

    stt, tts, llm, detector = ControlledStt(), FakeTts(), TrackedLlm(), SlowDetector()
    convo = conversation(llm, stt, tts, FakeOut(tts), turn_detector=detector, preempt_after=None)

    async def caller() -> AsyncIterator[bytes]:
        async for frame in utterance(stt, "do packet"):
            yield frame
        await stt.transcript("do packet", final=True)
        await detector.started.wait()
        yield b"S"
        await detector.cancelled.wait()
        assert llm.histories == []
        await stt.transcript("amul taaza", final=True)
        yield b"."
        await llm.started.wait()

    async with asyncio.timeout(2):
        await convo.run(caller())
    assert [h[-1]["content"] for h in llm.histories] == ["do packet amul taaza"]


async def test_threshold_and_history_are_passed_to_detector() -> None:
    class Detector:
        def __init__(self) -> None:
            self.histories: list[list[ChatTurn]] = []

        async def end_probability(self, history: Sequence[ChatTurn], text: str) -> float:
            self.histories.append(list(history))
            return 0.6

    tts, sink, llm, detector = FakeTts(), Sink(), TrackedLlm(), Detector()
    convo = conversation(
        llm, FakeStt(["doodh"]), tts, FakeOut(tts), sink=sink,
        turn_detector=detector, end_threshold=0.7, incomplete_wait=0.2, preempt_after=None,
    )  # fmt: skip
    convo.history.append({"role": "assistant", "content": "Kya chahiye?"})
    async with asyncio.timeout(2):
        # Hang-up drains a pending final decision before closing the reply queue.
        await convo.run(frames("SSS..."))
    assert detector.histories == [[{"role": "assistant", "content": "Kya chahiye?"}]]
    assert sink.traces[0].marks_ms()["end_of_turn"] >= 190
