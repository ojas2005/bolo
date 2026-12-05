import httpx

from bolo.observability import TurnTrace
from bolo.observability.sink import HttpTraceSink
from tests.conftest import TOKEN

FULL = {
    "speech_end": 0, "end_of_turn": 140, "stt_final": 185, "llm_first_token": 300,
    "first_phrase": 330, "tts_first_audio": 440, "playout_start": 462,
}  # fmt: skip


async def test_trace_round_trip_and_summary(shop: httpx.AsyncClient) -> None:
    for turn, shift in enumerate([0, 40, 80]):
        marks = {k: v + (shift if k != "speech_end" else 0) for k, v in FULL.items()}
        body = {"call_id": "call-1", "turn_no": turn, "marks": marks, "interrupted": turn == 2}
        assert (await shop.post("/traces", json=body)).status_code == 204
    summary = (await shop.get("/latency")).json()
    assert summary["traces"] == 3 and summary["interrupted"] == 1
    v2v = next(s for s in summary["spans"] if s["span"] == "voice_to_voice")
    assert v2v == {"span": "voice_to_voice", "budget_ms": 470, "n": 3, "p50": 502.0, "p90": 534.0}
    assert (await shop.get("/latency", params={"limit": 1})).json()["traces"] == 1


async def test_trace_validation_and_auth(shop: httpx.AsyncClient) -> None:
    bad = [
        {"call_id": "c", "turn_no": 1, "marks": {"lunch": 5}},
        {"call_id": "c", "turn_no": 1, "marks": {"speech_end": 0, "playout_start": 10**7}},
        {"call_id": "", "turn_no": 1, "marks": {}},
        {"call_id": "c", "turn_no": -1, "marks": {"speech_end": 0, "end_of_turn": 1}},
        {"call_id": "c", "turn_no": 1, "marks": {}},
        {"call_id": "c", "turn_no": 1, "marks": {"speech_end": 0}},
    ]
    for body in bad:
        assert (await shop.post("/traces", json=body)).status_code == 422, body
    anon = httpx.AsyncClient(transport=shop._transport, base_url="http://shop")
    assert (
        await anon.post(
            "/traces",
            json={"call_id": "c", "turn_no": 1, "marks": {"speech_end": 0, "end_of_turn": 9}},
        )
    ).status_code == 401
    assert (await anon.get("/latency")).status_code == 401


async def test_sink_records_a_turn_trace(shop: httpx.AsyncClient) -> None:
    trace = TurnTrace("call-9", 1)
    for stage, ms in FULL.items():
        trace.mark(stage, at=100 + ms / 1000)  # type: ignore[arg-type]
    await HttpTraceSink("http://shop", TOKEN, client=shop).record(trace)
    summary = (await shop.get("/latency")).json()
    assert summary["traces"] == 1
    assert next(s for s in summary["spans"] if s["span"] == "end_of_turn")["p50"] == 140.0


async def test_sink_never_raises() -> None:
    def down(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("backend down")

    client = httpx.AsyncClient(transport=httpx.MockTransport(down), base_url="http://shop")
    trace = TurnTrace("c", 1)
    trace.mark("speech_end", at=0.0)
    await HttpTraceSink("http://shop", "t", client=client).record(trace)  # no exception
