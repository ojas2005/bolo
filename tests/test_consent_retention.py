import asyncio
from datetime import UTC, datetime, timedelta

import httpx
import psycopg
import pytest

from bolo.dialogue.prompt import CONSENT_NOTICE
from bolo.dialogue.tools import HttpShopClient
from bolo.pipeline.orchestrator import Conversation
from bolo.shop.app import create_app
from bolo.shop.db import drop_all
from bolo.shop.retention import RETENTION_DAYS, delete_expired
from tests.conftest import DB_URL, TOKEN
from tests.test_orchestrator import (
    FakeLlm,
    FakeOut,
    FakeStt,
    FakeTts,
    ScriptedVad,
    conversation,
    frames,
)

NOTICE = "Yeh call record hoti hai, 30 din tak."


# --- consent notice -------------------------------------------------------------------------


async def test_every_call_starts_with_the_notice_by_default() -> None:
    tts = FakeTts()
    convo = Conversation(
        call_id="c", system="s", llm=FakeLlm([]), vad=ScriptedVad(), stt=FakeStt([]), tts=tts,
        audio_out=FakeOut(tts), greeting="Namaste, Sharma Kirana Store.",
    )  # fmt: skip
    await convo.run(frames("..."))
    assert " ".join(tts.phrases).startswith(CONSENT_NOTICE.split(",")[0])
    assert convo.notice_played


async def test_caller_talking_over_the_notice_cannot_cut_it_short() -> None:
    tts = FakeTts()
    out = FakeOut(tts, delay=0.01)  # the notice takes ~60 ms to play
    llm = FakeLlm(["Haan ji, bataiye."], token_delay=0)
    convo = conversation(llm, FakeStt(["ruko ek minute"]), tts, out, notice=NOTICE,
                         greeting="Namaste.")  # fmt: skip
    await convo.run(frames("S" * 20 + "..."))  # 400 ms of speech at once: a barge-in anywhere else

    assert out.cleared_at == []
    notice_chunks = [c for _, c in out.played if c.startswith((b"Yeh", b"30 din"))]
    assert len(notice_chunks) == 6, "both notice phrases play in full"
    assert convo.notice_played
    assert [m["content"] for m in convo.history] == [
        "Namaste.",
        "ruko ek minute",
        "Haan ji, bataiye.",
    ]


async def test_hanging_up_during_the_notice_is_recorded_as_not_played() -> None:
    tts = FakeTts()
    convo = conversation(FakeLlm([]), FakeStt([]), tts, FakeOut(tts, delay=0.05), notice=NOTICE)

    async def silence():  # type: ignore[no-untyped-def]
        while True:
            await asyncio.sleep(0.001)
            yield b"."

    call = asyncio.create_task(convo.run(silence()))
    await asyncio.sleep(0.03)
    call.cancel()
    await asyncio.gather(call, return_exceptions=True)
    assert not convo.notice_played


# --- call records ---------------------------------------------------------------------------


def _at(days_ago: float) -> datetime:
    return datetime.now(UTC) - timedelta(days=days_ago)


async def _rows(sql: str) -> list[tuple[object, ...]]:
    assert DB_URL
    async with await psycopg.AsyncConnection.connect(DB_URL) as c:
        return await (await c.execute(sql)).fetchall()


async def test_agent_records_a_call_and_a_resend_replaces_it(shop: httpx.AsyncClient) -> None:
    client = HttpShopClient("http://shop", TOKEN, client=shop)
    transcript = [{"role": "assistant", "content": "Namaste."}, {"role": "user", "content": "bas"}]
    await client.record_call("call-7", _at(0.01), _at(0), transcript, notice_played=True)  # type: ignore[arg-type]
    await client.record_call("call-7", _at(0.01), _at(0), transcript[:1], notice_played=True)  # type: ignore[arg-type]
    rows = await _rows("select id, notice_played, transcript from calls")
    assert rows == [("call-7", True, [{"role": "assistant", "content": "Namaste."}])]


async def test_call_validation_and_auth(shop: httpx.AsyncClient) -> None:
    ok = {"call_id": "c", "started_at": _at(1).isoformat(), "ended_at": _at(0).isoformat(),
          "notice_played": True, "transcript": []}  # fmt: skip
    bad = [
        {**ok, "ended_at": _at(2).isoformat()},  # ends before it starts
        {**ok, "started_at": "2026-12-05T10:00:00"},  # no timezone
        {**ok, "transcript": [{"role": "system", "content": "x"}]},
        {**ok, "call_id": ""},
        {k: v for k, v in ok.items() if k != "notice_played"},
    ]
    for body in bad:
        assert (await shop.post("/calls", json=body)).status_code == 422, body
    anon = httpx.AsyncClient(transport=shop._transport, base_url="http://shop")
    assert (await anon.post("/calls", json=ok)).status_code == 401
    assert (await shop.post("/calls", json=ok)).status_code == 204


# --- retention ------------------------------------------------------------------------------


async def _seed_old_and_new(shop: httpx.AsyncClient) -> None:
    for call_id, days in (("old", RETENTION_DAYS + 1), ("new", RETENTION_DAYS - 1)):
        body = {"call_id": call_id, "started_at": _at(days).isoformat(),
                "ended_at": _at(days - 0.01).isoformat(), "notice_played": True,
                "transcript": [{"role": "user", "content": "do packet doodh"}]}  # fmt: skip
        assert (await shop.post("/calls", json=body)).status_code == 204
        trace = {"call_id": call_id, "turn_no": 1, "marks": {"speech_end": 0, "end_of_turn": 90}}
        assert (await shop.post("/traces", json=trace)).status_code == 204
    assert DB_URL
    async with await psycopg.AsyncConnection.connect(DB_URL, autocommit=True) as c:
        await c.execute(
            "update turn_traces set created_at = now() - make_interval(days => %s)"
            " where call_id = 'old'",
            (RETENTION_DAYS + 1,),
        )


async def test_only_records_older_than_30_days_are_deleted(shop: httpx.AsyncClient) -> None:
    await _seed_old_and_new(shop)
    assert DB_URL
    async with await psycopg.AsyncConnection.connect(DB_URL, autocommit=True) as c:
        assert await delete_expired(c) == (1, 1, 0)
    assert await _rows("select id from calls") == [("new",)]
    assert await _rows("select call_id from turn_traces") == [("new",)]


async def test_the_api_deletes_old_records_on_its_own() -> None:
    if not DB_URL:
        pytest.skip("set BOLO_TEST_DATABASE_URL to run database tests")
    async with await psycopg.AsyncConnection.connect(DB_URL, autocommit=True) as c:
        await drop_all(c)
    app = create_app(DB_URL, api_token=TOKEN, retention_every=0.05)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        headers = {"Authorization": f"Bearer {TOKEN}"}
        async with httpx.AsyncClient(transport=transport, base_url="http://shop",
                                     headers=headers) as shop:  # fmt: skip
            await _seed_old_and_new(shop)
            for _ in range(40):  # the loop runs every 50 ms here (hourly by default)
                if await _rows("select id from calls") == [("new",)]:
                    break
                await asyncio.sleep(0.05)
    assert await _rows("select id from calls") == [("new",)]
    assert await _rows("select call_id from turn_traces") == [("new",)]


def test_the_notice_promises_the_same_window_the_job_enforces() -> None:
    assert f"{RETENTION_DAYS} din" in CONSENT_NOTICE
