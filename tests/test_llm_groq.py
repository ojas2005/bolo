import json
from typing import Any

import httpx
import pytest
from groq import AsyncGroq

from bolo.llm import ToolLoopError
from bolo.llm.groq import GroqProvider


def _chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
    return {
        "id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }  # fmt: skip


def _sse(*chunks: dict[str, Any]) -> bytes:
    return ("".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n").encode()


def _text(*parts: str) -> bytes:
    return _sse(*[_chunk({"content": p}) for p in parts], _chunk({}, "stop"))


def _call(index: int, cid: str, name: str, args: str) -> dict[str, Any]:
    return {"index": index, "id": cid, "type": "function",
            "function": {"name": name, "arguments": args}}  # fmt: skip


def _provider(responses: list[httpx.Response | bytes], seen: list[dict[str, Any]]) -> GroqProvider:
    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        r = responses[min(len(seen), len(responses)) - 1]
        if isinstance(r, httpx.Response):
            return r
        return httpx.Response(200, content=r, headers={"content-type": "text/event-stream"})

    client = AsyncGroq(
        api_key="test", http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    return GroqProvider(client, model="llama-3.3-70b-versatile")


class Tools:
    definitions = [
        {"name": "search_catalog", "description": "d", "input_schema": {"type": "object"}}
    ]

    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    async def run(self, name: str, args: object) -> tuple[str, bool]:
        self.calls.append((name, args))
        return '{"results": []}', False


HISTORY: list[Any] = [{"role": "user", "content": "namaste"}]


async def test_streams_text_with_system_first_and_no_tools() -> None:
    seen: list[dict[str, Any]] = []
    out = [
        t async for t in _provider([_text("Haan ji, ", "bataiye.")], seen).stream("sys", HISTORY)
    ]
    assert out == ["Haan ji, ", "bataiye."]
    assert seen[0]["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "namaste"},
    ]
    assert seen[0]["stream"] is True and seen[0]["model"] == "llama-3.3-70b-versatile"
    assert "tools" not in seen[0]


async def test_tool_call_split_across_chunks_round_trips() -> None:
    first = _sse(
        _chunk({"content": "Ek second. "}),
        _chunk({"tool_calls": [_call(0, "call_1", "search_catalog", '{"query": ')]}),
        _chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"amul taaza"}'}}]}),
        _chunk({}, "tool_calls"),
    )
    seen: list[dict[str, Any]] = []
    tools = Tools()
    p = _provider([first, _text("Amul Taaza 27 rupaye.")], seen)
    out = [t async for t in p.stream("sys", HISTORY, tools)]
    assert out == ["Ek second. ", "Amul Taaza 27 rupaye."]
    assert tools.calls == [("search_catalog", {"query": "amul taaza"})]
    assert seen[0]["tools"][0]["function"]["name"] == "search_catalog"
    msgs = seen[1]["messages"]
    assert msgs[2]["role"] == "assistant" and msgs[2]["content"] == "Ek second. "
    assert msgs[2]["tool_calls"][0]["function"]["arguments"] == '{"query": "amul taaza"}'
    assert msgs[3] == {"role": "tool", "tool_call_id": "call_1", "content": '{"results": []}'}


async def test_parallel_calls_run_in_index_order() -> None:
    first = _sse(
        _chunk({"tool_calls": [_call(1, "b", "search_catalog", '{"query": "doodh"}')]}),
        _chunk({"tool_calls": [_call(0, "a", "search_catalog", '{"query": "atta"}')]}),
        _chunk({}, "tool_calls"),
    )
    tools = Tools()
    _ = [t async for t in _provider([first, _text("ok")], []).stream("s", HISTORY, tools)]
    assert [a for _, a in tools.calls] == [{"query": "atta"}, {"query": "doodh"}]


async def test_bad_json_from_model_goes_back_as_tool_error() -> None:
    first = _sse(
        _chunk({"tool_calls": [_call(0, "a", "search_catalog", '{"query": ')]}),
        _chunk({}, "tool_calls"),
    )
    seen: list[dict[str, Any]] = []
    tools = Tools()
    _ = [t async for t in _provider([first, _text("ok")], seen).stream("s", HISTORY, tools)]
    assert tools.calls == []
    assert json.loads(seen[1]["messages"][-1]["content"])["error"] == "invalid_json"


async def test_truncated_call_is_not_run() -> None:
    body = _sse(
        _chunk({"tool_calls": [_call(0, "a", "search_catalog", '{"query": "at')]}),
        _chunk({}, "length"),
    )
    tools = Tools()
    _ = [t async for t in _provider([body], []).stream("s", HISTORY, tools)]
    assert tools.calls == []


async def test_groq_tool_use_failed_is_retried() -> None:
    rejected = httpx.Response(
        400, json={"error": {"code": "tool_use_failed", "message": "bad tool call"}}
    )
    seen: list[dict[str, Any]] = []
    out = [t async for t in _provider([rejected, _text("ok")], seen).stream("s", HISTORY, Tools())]
    assert out == ["ok"] and len(seen) == 2


async def test_other_400s_are_not_retried() -> None:
    from groq import BadRequestError

    bad = httpx.Response(400, json={"error": {"code": "model_not_found", "message": "no"}})
    seen: list[dict[str, Any]] = []
    with pytest.raises(BadRequestError):
        async for _ in _provider([bad], seen).stream("s", HISTORY, Tools()):
            pass
    assert len(seen) == 1


async def test_runaway_tool_loop_stops() -> None:
    body = _sse(
        _chunk({"tool_calls": [_call(0, "a", "search_catalog", "{}")]}), _chunk({}, "tool_calls")
    )
    with pytest.raises(ToolLoopError):
        async for _ in _provider([body], []).stream("s", HISTORY, Tools()):
            pass


async def test_a_dense_first_turn_one_call_per_round_is_not_a_loop() -> None:
    # BL-28 TS-24: three items plus delivery and payment, one tool call per round.
    round_ = _sse(
        _chunk({"tool_calls": [_call(0, "a", "search_catalog", "{}")]}), _chunk({}, "tool_calls")
    )
    p = _provider([round_] * 8 + [_text("Theek hai.")], [])
    assert "".join([t async for t in p.stream("s", HISTORY, Tools())]) == "Theek hai."


def test_from_key_uses_voice_friendly_limits() -> None:
    p = GroqProvider.from_key("test", "m")
    assert p._client.timeout == 10.0 and p._client.max_retries == 1


async def test_rounds_are_separated_by_a_space() -> None:
    first = _sse(
        _chunk({"content": "Theek hai."}),
        _chunk({"tool_calls": [_call(0, "a", "search_catalog", "{}")]}),
        _chunk({}, "tool_calls"),
    )
    p = _provider([first, _text("Aur kuch?")], [])
    out = [t async for t in p.stream("s", HISTORY, Tools())]
    assert "".join(out) == "Theek hai. Aur kuch?"


async def test_reply_ends_at_first_question_but_its_tools_still_run() -> None:
    first = _sse(
        _chunk({"content": "Aur kuch?Aur kuch chahiye?[waiting]"}),
        _chunk({"tool_calls": [_call(0, "a", "search_catalog", '{"query": "atta"}')]}),
        _chunk({}, "tool_calls"),
    )
    seen: list[dict[str, Any]] = []
    tools = Tools()
    out = [t async for t in _provider([first, _text("x")], seen).stream("s", HISTORY, tools)]
    assert "".join(out) == "Aur kuch?"
    assert tools.calls == [("search_catalog", {"query": "atta"})]
    assert len(seen) == 1


def _stream_error(message: str, **extra: str) -> bytes:
    body = {"error": {"message": message, **extra}}
    return f"event: error\ndata: {json.dumps(body)}\n\n".encode()


async def test_mid_stream_tool_parse_failure_is_retried() -> None:
    # Seen live (BL-28 eval, TS-22): Groq aborts the stream with an SSE error event.
    failed = _stream_error("Parsing failed. The model generated output that could not be parsed.",
                           failed_generation="<bad tool call>")  # fmt: skip
    seen: list[dict[str, Any]] = []
    out = [t async for t in _provider([failed, _text("ok")], seen).stream("s", HISTORY, Tools())]
    assert out == ["ok"] and len(seen) == 2


async def test_mid_stream_error_after_speaking_or_unrelated_is_raised() -> None:
    from groq import APIError

    spoke_then_failed = _sse(_chunk({"content": "Ek second."}))[
        : -len(b"data: [DONE]\n\n")
    ] + _stream_error("Parsing failed.", failed_generation="x")
    with pytest.raises(APIError):
        async for _ in _provider([spoke_then_failed], []).stream("s", HISTORY, Tools()):
            pass
    with pytest.raises(APIError):
        async for _ in _provider([_stream_error("Internal error")], []).stream("s", HISTORY):
            pass


async def test_a_failed_tool_call_after_a_spoken_question_ends_the_turn_on_it() -> None:
    # Seen live (BL-03 demo, gpt-oss-20b): "set_fulfilment<|channel|>commentary" after asking.
    asked_then_failed = _sse(_chunk({"content": "Delivery ya pickup?"}))[
        : -len(b"data: [DONE]\n\n")
    ] + _stream_error("Tool call validation failed", failed_generation="x")
    seen: list[dict[str, Any]] = []
    p = _provider([asked_then_failed, _text("never")], seen)
    out = [t async for t in p.stream("s", HISTORY, Tools())]
    assert "".join(out) == "Delivery ya pickup?" and len(seen) == 1


async def test_reasoning_effort_is_sent_only_when_configured() -> None:
    seen: list[dict[str, Any]] = []
    p = _provider([_text("ok")], seen)
    assert [t async for t in p.stream("s", HISTORY)] == ["ok"]
    assert "reasoning_effort" not in seen[0]  # Groq's own default unless asked
    p._reasoning_effort = "low"
    [t async for t in p.stream("s", HISTORY)]
    assert seen[1]["reasoning_effort"] == "low"
    assert GroqProvider.from_key("k", "m", reasoning_effort="low")._reasoning_effort == "low"
