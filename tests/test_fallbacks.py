import asyncio
import time
from collections.abc import AsyncIterator

import pytest

from bolo.dialogue.order import OrderSession
from bolo.dialogue.tools import OrderTools
from bolo.pipeline.fillers import APOLOGY, FillerCache
from bolo.pipeline.orchestrator import FALLBACK
from bolo.pipeline.stages import Transcript
from bolo.pipeline.warmup import warm_up
from tests.test_fillers import clip
from tests.test_orchestrator import (
    FAIL,
    FakeLlm,
    FakeOut,
    FakeStt,
    FakeTts,
    conversation,
    frames,
)
from tests.test_tools import FakeShop


class FailingTts(FakeTts):
    def __init__(self, failures: int) -> None:
        super().__init__()
        self.failures = failures
        self.failed_at: float | None = None

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        if text == "Doosra." and self.failures:
            self.phrases.append(text)
            self.failures -= 1
            self.failed_at = time.perf_counter()
            raise ConnectionError("TTS died")
        async for audio in super().synthesize(text):
            yield audio


@pytest.mark.parametrize("failures", [1, 2])
async def test_tts_retry_then_cached_apology_without_silence(failures: int) -> None:
    tts = FailingTts(failures)
    cache = await warm_up(FakeLlm([]), tts)
    assert cache and list(cache.apology) == clip(APOLOGY)
    tts.phrases.clear()
    out = FakeOut(tts)
    shop = FakeShop()
    convo = conversation(
        FakeLlm(["Pehla. Doosra. Teesra."], token_delay=0.02),
        FakeStt(["sawaal"]),
        tts,
        out,
        fillers=cache,
        tools=OrderTools(OrderSession("+919876543210"), shop),
    )
    async with asyncio.timeout(1):
        await convo.run(frames("SSS..."))
    assert tts.phrases.count("Doosra.") == 2
    played = [chunk for _, chunk in out.played]
    assert clip("Pehla.")[0] in played
    if failures == 1:
        assert played == clip("Pehla.") + clip("Doosra.") + clip("Teesra.")
        assert not shop.messages
    else:
        assert played[-3:] == clip(APOLOGY)
        assert APOLOGY not in tts.phrases  # cached; no request to the failed provider
        assert tts.failed_at is not None and out.played[-3][0] - tts.failed_at < 0.25
        assert len(shop.messages) == 1


@pytest.mark.parametrize("failure", ["send", "results", "close"])
@pytest.mark.parametrize("tts_down", [False, True])
async def test_stt_failure_records_callback_and_ends_cleanly(failure: str, tts_down: bool) -> None:
    class DyingStt(FakeStt):
        async def send(self, frame: bytes) -> None:
            if failure == "send" and self.speech == 2:
                raise ConnectionError("STT send died")
            await super().send(frame)

        async def results(self) -> AsyncIterator[Transcript]:
            async for transcript in super().results():
                if failure == "results":
                    raise ConnectionError("STT results died")
                yield transcript

        async def close(self) -> None:
            await super().close()
            if failure == "close":
                raise ConnectionError("STT close died")

    class DyingTts(FakeTts):
        async def synthesize(self, text: str) -> AsyncIterator[bytes]:
            if tts_down:
                raise ConnectionError("TTS also died")
            async for audio in super().synthesize(text):
                yield audio

    tts = DyingTts()
    cache = FillerCache([tuple(clip("Ji."))], tuple(clip(APOLOGY)))
    shop = FakeShop()
    out = FakeOut(tts)
    convo = conversation(
        FakeLlm(["Haan ji."]),
        DyingStt(["sawaal"]),
        tts,
        out,
        fillers=cache,
        tools=OrderTools(OrderSession("+919876543210"), shop),
    )
    async with asyncio.timeout(1):
        await convo.run(frames("SSS..."))
    assert [chunk for _, chunk in out.played][-3:] == clip(APOLOGY)
    assert len(shop.messages) == 1
    call_id, phone, text, reason = shop.messages[0]
    assert (call_id, phone, reason) == ("call-1", "+919876543210", "agent_failure")
    assert "call back" in text


@pytest.mark.parametrize("replies", [[FAIL, FAIL], [FAIL, "Haan ji.", FAIL]])
async def test_consecutive_llm_failures_end_but_success_resets_counter(
    replies: list[object],
) -> None:
    tts, shop = FakeTts(), FakeShop()
    out = FakeOut(tts)
    convo = conversation(
        FakeLlm(replies, token_delay=0),
        FakeStt(["sawaal"] * len(replies)),
        tts,
        out,
        tools=OrderTools(OrderSession("+919876543210"), shop),
    )
    async with asyncio.timeout(1):
        await convo.run(frames("SSS...." * len(replies)))
    heard = [m["content"] for m in convo.history if m["role"] == "assistant"]
    if len(replies) == 2:
        assert heard == [FALLBACK, APOLOGY]
        assert len(shop.messages) == 1
    else:
        assert heard == [FALLBACK, "Haan ji.", FALLBACK]
        assert not shop.messages


async def test_audio_output_failure_is_logged_and_ends_without_retry(caplog) -> None:
    class BrokenOut(FakeOut):
        attempts = 0

        async def play(self, chunk: bytes) -> None:
            self.attempts += 1
            raise ConnectionError("transport died")

    tts = FakeTts()
    out = BrokenOut(tts)
    async with asyncio.timeout(1):
        await conversation(FakeLlm(["Haan ji."]), FakeStt(["sawaal"]), tts, out).run(
            frames("SSS...")
        )
    assert out.attempts == 1
    assert "audio output failed" in caplog.text


async def test_callback_backend_failure_does_not_prevent_apology(caplog) -> None:
    async def fail(text: str) -> None:
        raise ConnectionError("shop down")

    tts = FakeTts()
    out = FakeOut(tts)
    convo = conversation(
        FakeLlm([FAIL, FAIL]),
        FakeStt(["one", "two"]),
        tts,
        out,
        on_failure=fail,
        turn_detector=None,
    )
    await convo.run(frames("SSS....SSS...."))
    assert [chunk for _, chunk in out.played][-3:] == clip(APOLOGY)
    assert "callback message could not be saved" in caplog.text


async def test_warmup_keeps_apology_if_fillers_fail() -> None:
    class BrokenFillers(FakeTts):
        async def synthesize(self, text: str) -> AsyncIterator[bytes]:
            if text != APOLOGY:
                raise ConnectionError("died after apology")
            async for audio in super().synthesize(text):
                yield audio

    cache = await warm_up(FakeLlm([]), BrokenFillers())
    assert cache and list(cache.apology) == clip(APOLOGY)


async def test_stt_dying_during_reply_cancels_reply_before_apology() -> None:
    started = asyncio.Event()

    class MidCallStt(FakeStt):
        async def send(self, frame: bytes) -> None:
            if started.is_set():
                raise ConnectionError("STT died mid-reply")
            await super().send(frame)

    class PlayingOut(FakeOut):
        async def play(self, chunk: bytes) -> None:
            await super().play(chunk)
            started.set()

    async def caller() -> AsyncIterator[bytes]:
        async for frame in frames("SSS..."):
            yield frame
        await started.wait()
        while True:  # failure must end the call without waiting for hang-up
            yield b"."
            await asyncio.sleep(0.001)

    tts, shop = FakeTts(), FakeShop()
    out = PlayingOut(tts)
    convo = conversation(
        FakeLlm(["Pehla. " + "Aur, " * 100]),
        MidCallStt(["sawaal"]),
        tts,
        out,
        tools=OrderTools(OrderSession("+919876543210"), shop),
    )
    async with asyncio.timeout(1):
        await convo.run(caller())
    assert [chunk for _, chunk in out.played][-3:] == clip(APOLOGY)
    assert len(shop.messages) == 1


async def test_two_accepted_preemptive_llm_failures_end_call() -> None:
    from tests.test_orchestrator import Sink
    from tests.test_preempt import ControlledStt, TrackedLlm, utterance

    class Completed(Sink):
        done = asyncio.Event()

        async def record(self, trace) -> None:
            await super().record(trace)
            self.done.set()

    llm, stt, tts, shop, sink = TrackedLlm(), ControlledStt(), FakeTts(), FakeShop(), Completed()
    llm.fail = True
    out = FakeOut(tts)
    convo = conversation(
        llm,
        stt,
        tts,
        out,
        preempt_after=0,
        turn_detector=None,
        sink=sink,
        tools=OrderTools(OrderSession("+919876543210"), shop),
    )

    async def caller() -> AsyncIterator[bytes]:
        for turn in range(2):
            llm.started.clear()
            llm.stream_closed.clear()
            async for frame in utterance(stt):
                yield frame
            await llm.stream_closed.wait()
            await stt.transcript("do packet doodh", final=True)
            if turn == 0:
                await sink.done.wait()
        await asyncio.Event().wait()  # second failure ends the open call

    async with asyncio.timeout(1):
        await convo.run(caller())
    assert len(llm.histories) == 2
    assert [m["content"] for m in convo.history if m["role"] == "assistant"] == [FALLBACK, APOLOGY]
    assert len(shop.messages) == 1
