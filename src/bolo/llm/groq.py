"""Groq chat completions (OpenAI-compatible) behind the LlmProvider interface."""

import json
from collections.abc import AsyncGenerator, Sequence
from typing import Any, Literal, cast

import httpx
from groq import APIError, AsyncGroq, DefaultAsyncHttpxClient, omit

from bolo.llm.base import (
    KEEPALIVE_S,
    MAX_TOOL_ROUNDS,
    ChatTurn,
    QuestionGate,
    ToolLoopError,
    ToolRunner,
)

MAX_TOOL_FORMAT_RETRIES = 2


class GroqProvider:
    def __init__(
        self,
        client: AsyncGroq,
        model: str,
        max_tokens: int = 1024,
        reasoning_effort: Literal["low", "medium", "high"] | None = None,
    ) -> None:
        self._client = client
        self._model = model
        self._max_tokens = max_tokens
        # gpt-oss reasons before it speaks; less effort can mean a sooner first token.
        self._reasoning_effort = reasoning_effort

    @classmethod
    def from_key(
        cls,
        api_key: str,
        model: str,
        reasoning_effort: Literal["low", "medium", "high"] | None = None,
    ) -> "GroqProvider":
        # The SDK default (60 s timeout, 2 retries) means minutes of silence on a stuck call.
        limits = httpx.Limits(
            max_connections=100, max_keepalive_connections=20, keepalive_expiry=KEEPALIVE_S
        )
        http = DefaultAsyncHttpxClient(limits=limits)
        client = AsyncGroq(api_key=api_key, timeout=10.0, max_retries=1, http_client=http)
        return cls(client, model, reasoning_effort=reasoning_effort)

    async def aclose(self) -> None:
        await self._client.close()

    async def warm(self) -> None:
        await self._client.models.list()  # free; leaves a TLS connection in the pool

    async def stream(
        self, system: str, history: Sequence[ChatTurn], tools: ToolRunner | None = None
    ) -> AsyncGenerator[str]:
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        messages += [{"role": t["role"], "content": t["content"]} for t in history]
        defs = [_function(d) for d in tools.definitions] if tools else None
        rounds = format_errors = 0
        gate = QuestionGate()
        while True:
            text: list[str] = []
            calls: dict[int, dict[str, str]] = {}
            finish: str | None = None
            try:
                response = await self._client.chat.completions.create(
                    model=self._model,
                    messages=cast(Any, messages),
                    tools=cast(Any, defs) if defs else omit,
                    max_tokens=self._max_tokens,
                    reasoning_effort=self._reasoning_effort or omit,
                    stream=True,
                )
                async with response as chunks:
                    async for chunk in chunks:
                        if not chunk.choices:
                            continue
                        choice = chunk.choices[0]
                        if choice.delta.content and (spoken := gate.feed(choice.delta.content)):
                            text.append(spoken)
                            yield spoken
                        for tc in choice.delta.tool_calls or []:
                            c = calls.setdefault(tc.index, {"id": "", "name": "", "args": ""})
                            c["id"] = tc.id or c["id"]
                            if tc.function:
                                c["name"] += tc.function.name or ""
                                c["args"] += tc.function.arguments or ""
                        finish = choice.finish_reason or finish
            except APIError as e:
                # Groq rejects a malformed tool call up front (a 400) or mid-stream (an SSE error
                # event, "Parsing failed"). Retry a bounded number of times, but never after this
                # round already spoke; any other error (rate limits included) is raised.
                format_errors += 1
                if text and gate.asked and _tool_failed(e):
                    return  # the spoken question stands; the call can run on the caller's answer
                if text or format_errors > MAX_TOOL_FORMAT_RETRIES or not _tool_failed(e):
                    raise
                continue
            format_errors = 0
            # "length" can cut a tool call short: only run calls from a finished tool turn.
            if not tools or not calls or finish != "tool_calls":
                return
            rounds += 1
            if rounds > MAX_TOOL_ROUNDS:
                raise ToolLoopError(f"{rounds} tool rounds in one turn")
            if text and not text[-1][-1:].isspace() and not gate.asked:
                yield " "  # keep "...theek hai." and the next round's words apart for the chunker
            ordered = [calls[i] for i in sorted(calls)]
            messages.append(
                {
                    "role": "assistant",
                    "content": "".join(text) or None,
                    "tool_calls": [
                        {"id": c["id"], "type": "function",
                         "function": {"name": c["name"], "arguments": c["args"]}}
                        for c in ordered
                    ],
                }
            )  # fmt: skip
            for c in ordered:  # in order: cart calls depend on each other
                try:
                    args: object = json.loads(c["args"] or "{}")
                except json.JSONDecodeError:
                    content = json.dumps({"error": "invalid_json", "hint": "Resend valid JSON."})
                else:
                    content, _ = await tools.run(c["name"], args)
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": content})
            if gate.asked:
                return  # tools ran; the caller answers the question before the model goes on


def _function(d: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": d["name"],
            "description": d["description"],
            "parameters": d["input_schema"],
        },
    }


def _tool_failed(e: APIError) -> bool:
    body = e.body if isinstance(e.body, dict) else {}
    err = body.get("error", body)  # a 400 wraps the error; a stream error event is the error
    return isinstance(err, dict) and (
        err.get("code") == "tool_use_failed" or "failed_generation" in err
    )
