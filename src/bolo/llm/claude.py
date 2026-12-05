from collections.abc import AsyncIterator, Sequence
from typing import Literal

from anthropic import AsyncAnthropic
from anthropic.types.beta import BetaAssistantMessageParam, BetaUserMessageParam

from bolo.llm.base import ChatTurn, LlmRefusal


class ClaudeProvider:
    """Claude over the Messages streaming API."""

    def __init__(
        self,
        client: AsyncAnthropic | None = None,
        model: str = "claude-opus-5-5",
        effort: Literal["low", "medium", "high"] = "low",  # short spoken replies: latency first
        max_tokens: int = 1024,  # spoken replies are a sentence or two
    ) -> None:
        self._client = client or AsyncAnthropic()
        self._model = model
        self._effort = effort
        self._max_tokens = max_tokens

    async def stream(self, system: str, history: Sequence[ChatTurn]) -> AsyncIterator[str]:
        async with self._client.beta.messages.stream(
            model=self._model,
            max_tokens=self._max_tokens,
            system=system,
            messages=[_to_param(t) for t in history],
            output_config={"effort": self._effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        ) as s:
            async for text in s.text_stream:
                yield text
            final = await s.get_final_message()
        if final.stop_reason == "refusal":
            raise LlmRefusal(final.stop_details.category if final.stop_details else None)


def _to_param(t: ChatTurn) -> BetaUserMessageParam | BetaAssistantMessageParam:
    if t["role"] == "user":
        return {"role": "user", "content": t["content"]}
    return {"role": "assistant", "content": t["content"]}
