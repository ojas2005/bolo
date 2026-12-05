import json
from typing import Any

import httpx2 as httpx
import pytest
from anthropic import AsyncAnthropic, DefaultAsyncHttpxClient

from bolo.llm import LlmRefusal
from bolo.llm.claude import ClaudeProvider, ToolLoopError

Block = tuple[str, ...]  # ("text", chunk, ...) or ("tool_use", id, name, json)


def _sse(stop_reason: str, *blocks: Block) -> bytes:
    msg = {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": [], "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 0},
    }  # fmt: skip
    ev: list[tuple[str, dict[str, Any]]] = [("message_start", {"message": msg})]
    for i, b in enumerate(blocks):
        if b[0] == "text":
            ev.append(
                ("content_block_start", {"index": i, "content_block": {"type": "text", "text": ""}})
            )
            ev += [
                ("content_block_delta", {"index": i, "delta": {"type": "text_delta", "text": t}})
                for t in b[1:]
            ]
        else:
            _, tid, name, args = b
            start = {"type": "tool_use", "id": tid, "name": name, "input": {}}
            ev.append(("content_block_start", {"index": i, "content_block": start}))
            delta = {"type": "input_json_delta", "partial_json": args}
            ev.append(("content_block_delta", {"index": i, "delta": delta}))
        ev.append(("content_block_stop", {"index": i}))
    ev += [
        ("message_delta", {"delta": {"stop_reason": stop_reason, "stop_sequence": None},
                           "usage": {"output_tokens": 1}}),
        ("message_stop", {}),
    ]  # fmt: skip
    return "".join(f"event: {e}\ndata: {json.dumps({'type': e, **d})}\n\n" for e, d in ev).encode()


def _provider(bodies: list[bytes], seen: list[dict[str, Any]]) -> ClaudeProvider:
    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        body = bodies[min(len(seen), len(bodies)) - 1]
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    transport = httpx.MockTransport(handler)
    client = AsyncAnthropic(
        api_key="test", http_client=DefaultAsyncHttpxClient(transport=transport)
    )
    return ClaudeProvider(client=client)


class Tools:
    definitions = [
        {"name": "search_catalog", "description": "d", "input_schema": {"type": "object"}}
    ]

    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    async def run(self, name: str, args: object) -> tuple[str, bool]:
        self.calls.append((name, args))
        return '{"results": []}', False


async def test_streams_text_and_sends_expected_request() -> None:
    seen: list[dict[str, Any]] = []
    p = _provider([_sse("end_turn", ("text", "Haan ji, ", "bataiye."))], seen)
    out = [t async for t in p.stream("sys", [{"role": "user", "content": "namaste"}])]
    assert out == ["Haan ji, ", "bataiye."]
    assert seen[0]["model"] == "claude-opus-5-5"
    assert seen[0]["fallbacks"] == "default"
    assert seen[0]["messages"] == [{"role": "user", "content": "namaste"}]
    assert "tools" not in seen[0]


async def test_refusal_raises() -> None:
    p = _provider([_sse("refusal")], [])
    with pytest.raises(LlmRefusal):
        async for _ in p.stream("sys", [{"role": "user", "content": "x"}]):
            pass


async def test_tool_round_trip_then_spoken_answer() -> None:
    seen: list[dict[str, Any]] = []
    first = _sse(
        "tool_use",
        ("text", "Ek second. "),
        ("tool_use", "toolu_1", "search_catalog", '{"query": "amul taaza"}'),
    )
    p = _provider([first, _sse("end_turn", ("text", "Amul Taaza 27 rupaye."))], seen)
    tools = Tools()
    out = [t async for t in p.stream("sys", [{"role": "user", "content": "taaza"}], tools)]
    assert out == ["Ek second. ", "Amul Taaza 27 rupaye."]  # already spaced: nothing added
    assert tools.calls == [("search_catalog", {"query": "amul taaza"})]
    assert seen[0]["tools"] == Tools.definitions
    second = seen[1]["messages"]
    assert [m["role"] for m in second] == ["user", "assistant", "user"]
    assert second[1]["content"][1]["type"] == "tool_use"
    assert second[2]["content"] == [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": '{"results": []}',
         "is_error": False}
    ]  # fmt: skip


async def test_parallel_calls_answered_in_one_message_in_order() -> None:
    seen: list[dict[str, Any]] = []
    first = _sse(
        "tool_use",
        ("tool_use", "t1", "search_catalog", '{"query": "atta"}'),
        ("tool_use", "t2", "search_catalog", '{"query": "doodh"}'),
    )
    p = _provider([first, _sse("end_turn", ("text", "ok"))], seen)
    tools = Tools()
    _ = [t async for t in p.stream("sys", [{"role": "user", "content": "x"}], tools)]
    assert [a for _, a in tools.calls] == [{"query": "atta"}, {"query": "doodh"}]
    assert [r["tool_use_id"] for r in seen[1]["messages"][2]["content"]] == ["t1", "t2"]


async def test_truncated_tool_input_is_not_run() -> None:
    body = _sse("max_tokens", ("tool_use", "t1", "search_catalog", '{"query": "at'))
    tools = Tools()
    _ = [
        t
        async for t in _provider([body], []).stream("s", [{"role": "user", "content": "x"}], tools)
    ]
    assert tools.calls == []


async def test_runaway_tool_loop_stops() -> None:
    body = _sse("tool_use", ("tool_use", "t", "search_catalog", '{"query": "x"}'))
    with pytest.raises(ToolLoopError):
        async for _ in _provider([body], []).stream(
            "s", [{"role": "user", "content": "x"}], Tools()
        ):
            pass


@pytest.mark.parametrize("spoke", [False, True])
async def test_bad_tool_json_retried_only_if_nothing_was_spoken(
    monkeypatch: pytest.MonkeyPatch, spoke: bool
) -> None:
    from anthropic.lib.streaming import _beta_messages

    real = _beta_messages.BetaAsyncMessageStream.get_final_message
    failures = [ValueError("unparseable tool input")]

    async def flaky(self: Any) -> Any:  # the SDK raises this for tool JSON it can't parse
        if failures:
            raise failures.pop()
        return await real(self)

    monkeypatch.setattr(_beta_messages.BetaAsyncMessageStream, "get_final_message", flaky)
    seen: list[dict[str, Any]] = []
    blocks: list[Block] = [("text", "Ek second.")] if spoke else []
    p = _provider([_sse("end_turn", *blocks)], seen)
    history: list[Any] = [{"role": "user", "content": "x"}]
    if spoke:
        with pytest.raises(ValueError):
            async for _ in p.stream("s", history, Tools()):
                pass
        assert len(seen) == 1  # not re-issued: the caller already heard "Ek second."
    else:
        _ = [t async for t in p.stream("s", history, Tools())]
        assert len(seen) == 2  # silent round re-issued


async def test_rounds_are_separated_by_a_space() -> None:
    first = _sse("tool_use", ("text", "Theek hai."), ("tool_use", "t1", "search_catalog", "{}"))
    p = _provider([first, _sse("end_turn", ("text", "Aur kuch?"))], [])
    out = [t async for t in p.stream("s", [{"role": "user", "content": "x"}], Tools())]
    assert "".join(out) == "Theek hai. Aur kuch?"


async def test_reply_ends_at_first_question_but_its_tools_still_run() -> None:
    seen: list[dict[str, Any]] = []
    first = _sse(
        "tool_use",
        ("text", "Aapka order 354 rupaye. Sahi hai? Haan, theek hai."),  # answers for the caller
        ("tool_use", "t1", "search_catalog", '{"query": "atta"}'),
    )
    tools = Tools()
    p = _provider([first, _sse("end_turn", ("text", "Delivery ya pickup?"))], seen)
    out = [t async for t in p.stream("s", [{"role": "user", "content": "x"}], tools)]
    assert "".join(out) == "Aapka order 354 rupaye. Sahi hai?"
    assert tools.calls == [("search_catalog", {"query": "atta"})]
    assert len(seen) == 1  # no new round after a question
