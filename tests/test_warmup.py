import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from typing import Any

import httpx
import httpx2
import pytest
from anthropic import AsyncAnthropic, DefaultAsyncHttpxClient
from groq import AsyncGroq

from bolo.llm import ChatTurn, ToolRunner
from bolo.llm.base import KEEPALIVE_S
from bolo.llm.claude import ClaudeProvider
from bolo.llm.groq import GroqProvider
from bolo.pipeline.fillers import APOLOGY, FillerCache
from bolo.pipeline.warmup import warm_up
from tests.test_orchestrator import FakeLlm, FakeOut, FakeStt, FakeTts, Sink, conversation, frames

CONNECT_S = 0.15  # stand-in for DNS + TCP + TLS to a provider


class ColdLlm(FakeLlm):
    """Pays CONNECT_S on its first request unless warm() opened the connection."""

    def __init__(self, replies: list[object]) -> None:
        super().__init__(replies, token_delay=0.001)
        self.connected = False

    async def warm(self) -> None:
        await self._connect()

    async def _connect(self) -> None:
        if not self.connected:
            await asyncio.sleep(CONNECT_S)
            self.connected = True

    async def stream(
        self, system: str, history: Sequence[ChatTurn], tools: ToolRunner | None = None
    ) -> AsyncGenerator[str]:
        await self._connect()
        async for token in super().stream(system, history, tools):
            yield token


class ColdTts(FakeTts):
    def __init__(self) -> None:
        super().__init__()
        self.connected = False

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        if not self.connected:
            await asyncio.sleep(CONNECT_S)
            self.connected = True
        async for chunk in super().synthesize(text):
            yield chunk


async def reply_waits(warm: bool) -> list[float]:
    """Seconds from end of turn to first reply audio, per caller turn."""
    llm, tts, sink = ColdLlm(["Theek hai.", "Haan ji."]), ColdTts(), Sink()
    fillers = await warm_up(llm, tts) if warm else None
    convo = conversation(llm, FakeStt(["do packet amul taaza", "bas itna hi"]), tts,
                         FakeOut(tts), sink=sink, fillers=fillers)  # fmt: skip
    # The gap outlasts a cold first reply (~0.3 s) so turn 2 never queues behind turn 1.
    await convo.run(frames("SSS...." + "." * 500 + "SSS...."))
    marks = [t.marks_ms() for t in sink.traces]
    return [(m["playout_start"] - m["end_of_turn"]) / 1000 for m in marks]


async def test_first_turn_is_as_fast_as_later_turns_after_warm_up() -> None:
    cold_first, cold_second = await reply_waits(warm=False)
    warm_first, warm_second = await reply_waits(warm=True)
    ms = [round(x * 1000) for x in (cold_first, cold_second, warm_first, warm_second)]
    print("cold first/second ms: {} {}; warm first/second ms: {} {}".format(*ms))
    assert cold_first - cold_second > 1.5 * CONNECT_S  # LLM + TTS connect on the first turn
    assert abs(warm_first - warm_second) < CONNECT_S / 3


async def test_warm_up_returns_the_filler_cache_and_warms_the_llm() -> None:
    llm, tts = FakeLlm([]), FakeTts()
    cache = await warm_up(llm, tts, filler_texts=("Haan ji.",))
    assert isinstance(cache, FillerCache) and llm.warmed
    assert tts.phrases == [APOLOGY, "Haan ji."]


async def test_a_provider_failing_to_warm_never_blocks_the_call(caplog: Any) -> None:
    class BrokenLlm(FakeLlm):
        async def warm(self) -> None:
            raise ConnectionError("llm down")

    class BrokenTts(FakeTts):
        async def synthesize(self, text: str) -> AsyncIterator[bytes]:
            raise ConnectionError("tts down")
            yield b""

    assert isinstance(await warm_up(BrokenLlm([]), FakeTts()), FillerCache)
    llm = FakeLlm([])
    assert await warm_up(llm, BrokenTts()) is None and llm.warmed
    assert "LLM failed" in caplog.text and "TTS failed" in caplog.text


async def test_cancelling_warm_up_propagates() -> None:
    class SlowLlm(FakeLlm):
        async def warm(self) -> None:
            await asyncio.sleep(10)

    task = asyncio.create_task(warm_up(SlowLlm([]), FakeTts()))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_claude_warm_is_a_free_models_request() -> None:
    seen: list[str] = []

    def handler(req: httpx2.Request) -> httpx2.Response:
        seen.append(f"{req.method} {req.url.path}?{req.url.query.decode()}")
        return httpx2.Response(200, json={"data": [], "has_more": False, "first_id": None,
                                          "last_id": None})  # fmt: skip

    client = AsyncAnthropic(
        api_key="test", http_client=DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler))
    )
    await ClaudeProvider(client=client).warm()
    assert seen == ["GET /v1/models?limit=1"]


async def test_groq_warm_is_a_free_models_request() -> None:
    seen: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(f"{req.method} {req.url.path}")
        return httpx.Response(200, json={"object": "list", "data": []})

    client = AsyncGroq(
        api_key="test", http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    await GroqProvider(client, model="m").warm()
    assert seen == ["GET /openai/v1/models"]


def _keepalive(http_client: object) -> float:
    pool = http_client._transport._pool  # type: ignore[attr-defined]
    return float(pool._keepalive_expiry)


def test_default_clients_keep_connections_alive_between_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    assert _keepalive(ClaudeProvider()._client._client) == KEEPALIVE_S
    assert _keepalive(GroqProvider.from_key("test", "m")._client._client) == KEEPALIVE_S
    assert json.dumps(KEEPALIVE_S) == "120.0"
