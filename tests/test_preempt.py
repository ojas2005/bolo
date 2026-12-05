import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from statistics import median
from typing import Any

import pytest

from bolo.llm import ChatTurn, ToolRunner
from bolo.pipeline.orchestrator import FALLBACK
from bolo.pipeline.stages import Transcript
from tests.test_orchestrator import FakeLlm, FakeOut, FakeStt, FakeTts, Sink, conversation, frames

INTERIM = "do packet doodh"
FINAL = "do packet dahi"


class ControlledStt(FakeStt):
    """The caller script controls transcript delivery independently of audio frames."""

    def __init__(self) -> None:
        super().__init__([])

    async def send(self, frame: bytes) -> None:
        pass

    async def transcript(self, text: str, *, final: bool = False) -> None:
        await self.q.put(Transcript(text, final=final))


class RecordingTools:
    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.definitions: list[dict[str, Any]] = [{"name": "add_item"}]
        self.calls: list[tuple[str, object]] = []

    async def run(self, name: str, args: object) -> tuple[str, bool]:
        self.events.append("tool")
        self.calls.append((name, args))
        return "added", False


class NotifyingOut(FakeOut):
    def __init__(self, tts: FakeTts) -> None:
        super().__init__(tts)
        self.playing = asyncio.Event()

    async def play(self, chunk: bytes) -> None:
        await super().play(chunk)
        self.playing.set()


class TrackedLlm(FakeLlm):
    def __init__(self, *, delay: float = 0, tool_text: str | None = None) -> None:
        super().__init__([], token_delay=delay)
        self.tool_text = tool_text
        self.started = asyncio.Event()
        self.tool_waiting = asyncio.Event()
        self.closed: list[int] = []
        self.stream_closed = asyncio.Event()
        self.tasks: list[asyncio.Task[object] | None] = []
        self.definitions: list[dict[str, Any]] | None = None
        self.release_tail = asyncio.Event()
        self.release_tail.set()
        self.fail = False

    async def stream(
        self, system: str, history: Sequence[ChatTurn], tools: ToolRunner | None = None
    ) -> AsyncGenerator[str]:
        self.histories.append(list(history))
        call = len(self.histories)
        self.tasks.append(asyncio.current_task())
        self.started.set()
        try:
            if history[-1]["content"] == self.tool_text:
                assert tools is not None
                self.definitions = tools.definitions
                self.tool_waiting.set()
                await tools.run("add_item", {"name": "doodh", "quantity": 2})
            await asyncio.sleep(self.delay)
            if self.fail:
                raise RuntimeError("provider down")
            yield "Dahi. " if history[-1]["content"] == FINAL else "Doodh. "
            await self.release_tail.wait()
            yield "Aur kuch? "
        finally:
            self.closed.append(call)
            self.stream_closed.set()


async def utterance(stt: ControlledStt, text: str = INTERIM) -> AsyncIterator[bytes]:
    async for frame in frames("SSS"):
        yield frame
    await stt.transcript(text)
    async for frame in frames("."):
        yield frame


async def test_preemption_reduces_median_wait_and_reuses_one_call() -> None:
    async def caller(
        stt: ControlledStt, out: FakeOut, llm: TrackedLlm, preempt_after: float | None
    ) -> AsyncIterator[bytes]:
        async for frame in utterance(stt):
            yield frame
        # 100 ms margin beyond the 100 ms stability + 200 ms first-token delays.
        await asyncio.sleep(0.4)
        assert out.played == [], "speculation must not speak before confirmation"
        assert len(llm.histories) == (1 if preempt_after is not None else 0)
        await stt.transcript(INTERIM, final=True)
        async for frame in frames("." * 30):
            yield frame

    waits: dict[str, list[float]] = {"preempt": [], "normal": []}
    llm_waits: dict[str, list[float]] = {"preempt": [], "normal": []}
    for label, preempt_after in (("preempt", 0.1), ("normal", None)):
        for _ in range(3):
            stt, tts, sink = ControlledStt(), FakeTts(), Sink()
            llm = TrackedLlm(delay=0.2)
            out = FakeOut(tts)
            convo = conversation(llm, stt, tts, out, preempt_after=preempt_after, sink=sink)

            async with asyncio.timeout(3):
                await convo.run(caller(stt, out, llm, preempt_after))
            marks = sink.traces[0].marks_ms()
            waits[label].append(marks["playout_start"] - marks["end_of_turn"])
            llm_waits[label].append(max(0, marks["llm_first_token"] - marks["end_of_turn"]))
            if preempt_after is not None:
                assert marks["llm_first_token"] < marks["end_of_turn"] - 50
            assert len(llm.histories) == 1
            assert tts.phrases == ["Doodh.", "Aur kuch?"]
    early, normal = median(waits["preempt"]), median(waits["normal"])
    assert early < 80
    assert normal > 180
    assert normal - early > 120
    print(f"median end_of_turn -> audio: preempt {early:.1f} ms; disabled {normal:.1f} ms")
    print(
        "median end_of_turn -> LLM token: "
        f"preempt {median(llm_waits['preempt']):.1f} ms; "
        f"disabled {median(llm_waits['normal']):.1f} ms"
    )


async def test_changed_final_discards_buffer_and_keeps_only_final_history() -> None:
    stt, tts, sink = ControlledStt(), FakeTts(), Sink()
    llm = TrackedLlm()
    llm.release_tail.clear()  # keep the speculative provider stream open after its first token
    out = FakeOut(tts)
    convo = conversation(llm, stt, tts, out, preempt_after=0.01, sink=sink)

    async def caller() -> AsyncIterator[bytes]:
        async for frame in utterance(stt):
            yield frame
        await llm.started.wait()
        await asyncio.sleep(0.03)
        assert convo.history == [] and out.played == []
        llm.started.clear()
        await stt.transcript(FINAL, final=True)
        await llm.started.wait()
        assert llm.closed == [1], "discarded stream must close before the fresh call"
        assert llm.tasks[0] is not None and llm.tasks[0].done()
        llm.release_tail.set()
        yield b"."

    async with asyncio.timeout(2):
        await convo.run(caller())
    assert [h[-1]["content"] for h in llm.histories] == [INTERIM, FINAL]
    assert convo.history == [
        {"role": "user", "content": FINAL},
        {"role": "assistant", "content": "Dahi. Aur kuch?"},
    ]
    assert tts.phrases == ["Dahi.", "Aur kuch?"]
    marks = sink.traces[0].marks_ms()
    assert marks["llm_first_token"] >= marks["end_of_turn"]


@pytest.mark.parametrize("confirmed", [False, True])
async def test_tools_wait_for_matching_final_and_caller_turn_callback(confirmed: bool) -> None:
    stt, tts = ControlledStt(), FakeTts()
    events: list[str] = []
    tools = RecordingTools(events)
    llm = TrackedLlm(tool_text=INTERIM)
    out = FakeOut(tts)
    convo = conversation(
        llm, stt, tts, out, tools=tools, preempt_after=0.01,
        on_caller_turn=lambda: events.append("caller"),
    )  # fmt: skip

    async def caller() -> AsyncIterator[bytes]:
        async for frame in utterance(stt):
            yield frame
        await llm.tool_waiting.wait()
        await asyncio.sleep(0.03)
        assert llm.definitions is tools.definitions
        assert tools.calls == [] and events == [] and out.played == []
        await stt.transcript(INTERIM if confirmed else FINAL, final=True)
        async for frame in frames("." * 30):
            yield frame

    async with asyncio.timeout(2):
        await convo.run(caller())
    assert events == (["caller", "tool"] if confirmed else ["caller"])
    assert tools.calls == ([("add_item", {"name": "doodh", "quantity": 2})] if confirmed else [])
    assert len(llm.histories) == (1 if confirmed else 2)
    assert llm.closed == list(range(1, len(llm.histories) + 1))
    assert llm.tasks[0] is not None and llm.tasks[0].done()


@pytest.mark.parametrize("ending", ["speech_start", "hangup", "cancel"])
async def test_discard_closes_stream_cancels_tools_and_leaves_no_tasks(ending: str) -> None:
    stt, tts = ControlledStt(), FakeTts()
    events: list[str] = []
    tools = RecordingTools(events)
    llm = TrackedLlm(tool_text=INTERIM)
    out = FakeOut(tts)
    convo = conversation(llm, stt, tts, out, tools=tools, preempt_after=0.01)
    waiting = asyncio.Event()

    async def caller() -> AsyncIterator[bytes]:
        async for frame in utterance(stt):
            yield frame
        await llm.tool_waiting.wait()
        if ending == "speech_start":
            yield b"S"
            assert llm.closed == [1], "speech_start must await stream closure"
            assert llm.tasks[0] is not None and llm.tasks[0].done()
        elif ending == "cancel":
            waiting.set()
            await asyncio.Event().wait()

    async with asyncio.timeout(2):
        call = asyncio.create_task(convo.run(caller()))
        if ending == "cancel":
            await waiting.wait()
            call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await call
        else:
            await call
    assert llm.closed == [1]
    assert llm.tasks[0] is not None and llm.tasks[0].done()
    assert tools.calls == [] and events == [] and out.played == [] and convo.history == []


@pytest.mark.parametrize("final", [" DO packet DOODH!!! ", "do packet\n doodh", "दो पैकेट दूध।"])
async def test_normalized_match_consumes_buffer_and_continues_streaming(final: str) -> None:
    stt, tts = ControlledStt(), FakeTts()
    llm = TrackedLlm()
    llm.release_tail.clear()
    out = NotifyingOut(tts)
    convo = conversation(llm, stt, tts, out, preempt_after=0.01)
    interim = "दो पैकेट दूध" if final.startswith("दो") else INTERIM

    async def caller() -> AsyncIterator[bytes]:
        async for frame in utterance(stt, interim):
            yield frame
        await llm.started.wait()
        await stt.transcript(final, final=True)
        await out.playing.wait()
        assert llm.closed == [], "buffered tokens must play while generation continues"
        llm.release_tail.set()
        yield b"."

    async with asyncio.timeout(2):
        await convo.run(caller())
    assert len(llm.histories) == 1 and llm.closed == [1]
    assert convo.history[0]["content"] == final.strip()
    assert tts.phrases == ["Doodh.", "Aur kuch?"]


async def test_preemptive_failure_speaks_fallback() -> None:
    stt, tts, sink = ControlledStt(), FakeTts(), Sink()
    llm = TrackedLlm()
    llm.fail = True
    convo = conversation(llm, stt, tts, FakeOut(tts), preempt_after=0.01, sink=sink)

    async def caller() -> AsyncIterator[bytes]:
        async for frame in utterance(stt):
            yield frame
        await llm.started.wait()
        await asyncio.sleep(0.03)
        await stt.transcript(INTERIM, final=True)
        async for frame in frames("." * 30):
            yield frame

    async with asyncio.timeout(2):
        await convo.run(caller())
    assert len(llm.histories) == 1
    assert convo.history[-1]["content"] == FALLBACK
    assert tts.phrases == ["Maaf kijiye,", "ek baar phir boliye?"]
    assert "llm_first_token" not in sink.traces[0].marks_ms()


async def test_barge_in_closes_an_accepted_preemptive_stream() -> None:
    stt, tts, sink = ControlledStt(), FakeTts(), Sink()
    llm = TrackedLlm()
    llm.release_tail.clear()
    out = NotifyingOut(tts)
    convo = conversation(llm, stt, tts, out, sink=sink)  # exercise the default delay too

    async def caller() -> AsyncIterator[bytes]:
        async for frame in utterance(stt):
            yield frame
        await llm.started.wait()
        await stt.transcript(INTERIM, final=True)
        await out.playing.wait()
        await stt.transcript("ruko ek minute")
        async for frame in frames("S" * 20):
            yield frame

    async with asyncio.timeout(2):
        await convo.run(caller())
    assert len(llm.histories) == 1 and llm.closed == [1]
    assert llm.tasks[0] is not None and llm.tasks[0].done()
    assert len(out.cleared_at) == 1 and sink.traces[0].interrupted
    assert convo.history[-1]["content"] == "Doodh."


async def test_empty_final_cancels_speculation() -> None:
    stt, tts = ControlledStt(), FakeTts()
    llm = TrackedLlm()
    llm.release_tail.clear()
    convo = conversation(llm, stt, tts, FakeOut(tts), preempt_after=0.01)

    async def caller() -> AsyncIterator[bytes]:
        async for frame in utterance(stt):
            yield frame
        await llm.started.wait()
        await stt.transcript("", final=True)
        await llm.stream_closed.wait()
        assert llm.tasks[0] is not None and llm.tasks[0].done()
        yield b"."

    async with asyncio.timeout(2):
        await convo.run(caller())
    assert convo.history == [] and tts.phrases == []


async def test_stability_timer_resets_on_changes_but_not_repeated_interims() -> None:
    stt, tts = ControlledStt(), FakeTts()
    llm = TrackedLlm()
    convo = conversation(llm, stt, tts, FakeOut(tts), preempt_after=0.15)

    async def caller() -> AsyncIterator[bytes]:
        async for frame in frames("SSS"):
            yield frame
        await stt.transcript("do packet", final=True)
        await stt.transcript("doodh")
        await asyncio.sleep(0.2)
        assert llm.histories == [], "stable text during speech must not start the LLM"
        yield b"."
        await asyncio.sleep(0.08)
        await stt.transcript("dahi")
        await asyncio.sleep(0.1)
        assert llm.histories == [], "changed text must stay stable for the full delay"
        for _ in range(5):
            await stt.transcript("dahi")
            await asyncio.sleep(0.04)
        assert len(llm.histories) == 1, "identical interim updates must not postpone generation"
        assert llm.histories[0][-1]["content"] == FINAL
        await stt.transcript("dahi", final=True)
        async for frame in frames("." * 30):
            yield frame

    async with asyncio.timeout(3):
        await convo.run(caller())
    assert len(llm.histories) == 1
    assert convo.history[0]["content"] == FINAL


async def test_disabled_preemption_never_calls_llm_without_final() -> None:
    stt, tts = ControlledStt(), FakeTts()
    llm = TrackedLlm()
    convo = conversation(llm, stt, tts, FakeOut(tts), preempt_after=None)

    async def caller() -> AsyncIterator[bytes]:
        async for frame in utterance(stt):
            yield frame
        await asyncio.sleep(0.3)

    await convo.run(caller())
    assert llm.histories == [] and convo.history == []
