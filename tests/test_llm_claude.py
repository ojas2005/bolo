import json

import httpx2 as httpx
import pytest
from anthropic import AsyncAnthropic, DefaultAsyncHttpxClient

from bolo.llm import LlmRefusal
from bolo.llm.claude import ClaudeProvider


def _sse(stop_reason: str, texts: list[str]) -> bytes:
    msg = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 0},
    }
    events: list[tuple[str, dict[str, object]]] = [
        ("message_start", {"type": "message_start", "message": msg}),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        ),
    ]
    events += [
        (
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": t}},
        )
        for t in texts
    ]
    events += [
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": len(texts)},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    return "".join(f"event: {e}\ndata: {json.dumps(d)}\n\n" for e, d in events).encode()


def _provider(body: bytes, seen: list[dict[str, object]]) -> ClaudeProvider:
    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    client = AsyncAnthropic(
        api_key="test", http_client=DefaultAsyncHttpxClient(transport=httpx.MockTransport(handler))
    )
    return ClaudeProvider(client=client)


async def test_streams_text_and_sends_expected_request() -> None:
    seen: list[dict[str, object]] = []
    p = _provider(_sse("end_turn", ["Haan ji, ", "bataiye."]), seen)
    out = [t async for t in p.stream("sys", [{"role": "user", "content": "namaste"}])]
    assert out == ["Haan ji, ", "bataiye."]
    assert seen[0]["model"] == "claude-opus-5-5"
    assert seen[0]["fallbacks"] == "default"
    assert seen[0]["messages"] == [{"role": "user", "content": "namaste"}]


async def test_refusal_raises() -> None:
    p = _provider(_sse("refusal", []), [])
    with pytest.raises(LlmRefusal):
        async for _ in p.stream("sys", [{"role": "user", "content": "x"}]):
            pass
