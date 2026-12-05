from collections.abc import AsyncGenerator, Sequence
from typing import Any, Literal, cast

import httpx2
from anthropic import AsyncAnthropic, DefaultAsyncHttpxClient, omit
from anthropic.types.beta import (
    BetaAssistantMessageParam,
    BetaMessage,
    BetaMessageParam,
    BetaToolResultBlockParam,
    BetaToolUnionParam,
    BetaUserMessageParam,
)

from bolo.llm.base import (
    KEEPALIVE_S,
    MAX_TOOL_ROUNDS,
    ChatTurn,
    LlmRefusal,
    QuestionGate,
    ToolLoopError,
    ToolRunner,
)

__all__ = ["ClaudeProvider", "ToolLoopError"]

MAX_BAD_JSON_RETRIES = 2


class ClaudeProvider:
    """Claude over the Messages streaming API, with an optional tool loop."""

    def __init__(
        self,
        client: AsyncAnthropic | None = None,
        model: str = "claude-opus-5-5",
        effort: Literal["low", "medium", "high"] = "low",  # short spoken replies: latency first
        max_tokens: int = 1024,  # spoken replies are a sentence or two
    ) -> None:
        self._client = client or AsyncAnthropic(
            http_client=DefaultAsyncHttpxClient(
                limits=httpx2.Limits(
                    max_connections=1000,
                    max_keepalive_connections=100,
                    keepalive_expiry=KEEPALIVE_S,
                )
            )
        )
        self._model = model
        self._effort = effort
        self._max_tokens = max_tokens

    async def warm(self) -> None:
        await self._client.models.list(limit=1)  # free; leaves a TLS connection in the pool

    async def stream(
        self, system: str, history: Sequence[ChatTurn], tools: ToolRunner | None = None
    ) -> AsyncGenerator[str]:
        messages: list[BetaMessageParam] = [_to_param(t) for t in history]
        defs = cast(list[BetaToolUnionParam], tools.definitions) if tools else []
        rounds = bad_json = 0
        gate = QuestionGate()
        while True:
            spoke = False
            last = ""
            try:
                async with self._client.beta.messages.stream(
                    model=self._model,
                    max_tokens=self._max_tokens,
                    system=system,
                    messages=messages,
                    output_config={"effort": self._effort},
                    betas=["server-side-fallback-2026-07-01"],
                    fallbacks="default",
                    tools=defs or omit,
                ) as s:
                    async for chunk in s.text_stream:
                        if text := gate.feed(chunk):
                            spoke, last = True, text
                            yield text
                    final = await s.get_final_message()
            except ValueError:
                # Tool input JSON the SDK could not parse at all (eager input streaming).
                # No tool_use id to answer, so re-issue the turn, a bounded number of times,
                # but never after this round already spoke: the caller would hear it twice.
                bad_json += 1
                if spoke or bad_json > MAX_BAD_JSON_RETRIES:
                    raise
                continue
            bad_json = 0
            if final.stop_reason == "refusal":
                raise LlmRefusal(final.stop_details.category if final.stop_details else None)
            calls = [b for b in final.content if b.type == "tool_use"]
            # max_tokens can cut a tool input short and it still parses: never run those.
            if not tools or not calls or final.stop_reason != "tool_use":
                return
            rounds += 1
            if rounds > MAX_TOOL_ROUNDS:
                raise ToolLoopError(f"{rounds} tool rounds in one turn")
            if last and not last[-1].isspace() and not gate.asked:
                yield " "  # keep "...theek hai." and the next round's words apart for the chunker
            messages.append(_assistant(final))
            results: list[BetaToolResultBlockParam] = []
            for call in calls:  # in order: cart calls depend on each other
                content, is_error = await tools.run(call.name, call.input)
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": call.id,
                        "content": content,
                        "is_error": is_error,
                    }
                )
            if gate.asked:
                return  # tools ran; the caller answers the question before the model goes on
            # All results for one assistant turn go back in a single user message.
            messages.append({"role": "user", "content": results})


def _assistant(final: BetaMessage) -> BetaAssistantMessageParam:
    # Pass the content back unchanged: thinking blocks must be replayed as they came.
    return {"role": "assistant", "content": cast(Any, final.content)}


def _to_param(t: ChatTurn) -> BetaUserMessageParam | BetaAssistantMessageParam:
    if t["role"] == "user":
        return {"role": "user", "content": t["content"]}
    return {"role": "assistant", "content": t["content"]}
