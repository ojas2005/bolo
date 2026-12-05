import asyncio
import time
from collections.abc import AsyncIterator, Sequence

from bolo.llm import ChatTurn, LlmProvider, ToolRunner


class FakeProvider:
    """Emits a token every 10 ms forever and records when its stream is closed."""

    async def warm(self) -> None:
        pass

    def __init__(self) -> None:
        self.closed_at: float | None = None

    async def stream(
        self, system: str, history: Sequence[ChatTurn], tools: ToolRunner | None = None
    ) -> AsyncIterator[str]:
        try:
            while True:
                await asyncio.sleep(0.01)
                yield "tok "
        finally:
            self.closed_at = time.perf_counter()


async def test_tokens_stream_and_cancel_stops_within_50ms() -> None:
    provider: LlmProvider = FakeProvider()
    got: list[str] = []

    async def consume() -> None:
        async for t in provider.stream("sys", [{"role": "user", "content": "namaste"}]):
            got.append(t)

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.05)
    assert got, "tokens should arrive while generating"
    cancelled_at = time.perf_counter()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert isinstance(provider, FakeProvider) and provider.closed_at is not None
    assert provider.closed_at - cancelled_at < 0.05


async def test_early_break_under_aclosing_closes_stream() -> None:
    from contextlib import aclosing

    provider = FakeProvider()
    async with aclosing(provider.stream("sys", [])) as tokens:
        async for _ in tokens:
            break
    assert provider.closed_at is not None


def test_question_gate() -> None:
    from bolo.llm.base import QuestionGate

    g = QuestionGate()
    assert [g.feed(t) for t in ["Theek ", "hai. Aur ", "kuch? Haan ", "ji."]] == [
        "Theek ", "hai. Aur ", "kuch?", "",
    ]  # fmt: skip
    assert g.asked
