import asyncio
import json

import httpx
import psycopg
import pytest

from bolo.dialogue.order import OrderSession
from bolo.dialogue.tools import HttpShopClient, OrderTools
from bolo.shop.retention import delete_expired
from tests.conftest import DB_URL, TOKEN
from tests.test_dashboard_api import live_server  # noqa: F401 - shared live SSE fixture
from tests.test_fallbacks import FAIL, FakeLlm, FakeOut, FakeStt, FakeTts, conversation, frames

MESSAGE = {
    "call_id": "call-1",
    "phone": "9876543210",
    "text": "Please call about credit.",
    "reason": "caller",
}


async def test_messages_create_list_handle(shop: httpx.AsyncClient) -> None:
    response = await shop.post("/messages", json=MESSAGE)
    assert response.status_code == 201
    message = response.json()
    assert message["phone"] == "+919876543210" and not message["handled"]
    assert message["created_at"]
    assert (await shop.get("/messages?handled=false")).json() == [message]
    assert (await shop.get("/messages?handled=true")).json() == []
    response = await shop.patch(f"/messages/{message['id']}", json={"handled": True})
    assert response.status_code == 200 and response.json()["handled"]
    assert (await shop.get("/messages?handled=false")).json() == []
    assert len((await shop.get("/messages?handled=true")).json()) == 1
    assert (await shop.patch("/messages/99999", json={"handled": True})).status_code == 404
    assert (
        await shop.patch(f"/messages/{message['id']}", json={"handled": True})
    ).status_code == 200


@pytest.mark.parametrize(
    "patch",
    [
        {"call_id": ""},
        {"call_id": "x" * 65},
        {"phone": "invalid"},
        {"phone": " " * 33},
        {"text": ""},
        {"text": "   "},
        {"text": "x" * 501},
        {"reason": "unknown"},
        {"handled": True},
    ],
)
async def test_message_validation(shop: httpx.AsyncClient, patch: dict[str, object]) -> None:
    assert (await shop.post("/messages", json={**MESSAGE, **patch})).status_code == 422
    assert (await shop.get("/messages")).json() == []


async def test_message_auth_and_patch_validation(shop: httpx.AsyncClient) -> None:
    message = (await shop.post("/messages", json=MESSAGE)).json()
    path = f"/messages/{message['id']}"
    async with httpx.AsyncClient(transport=shop._transport, base_url="http://shop") as anon:
        assert (await anon.post("/messages", json=MESSAGE)).status_code == 401
        assert (await anon.get("/messages")).status_code == 401
        assert (await anon.patch(path, json={"handled": True})).status_code == 401
        await anon.post("/auth/login", json={"token": TOKEN})
        assert (await anon.get("/messages")).status_code == 200
        assert (await anon.patch(path, json={"handled": True})).status_code == 200
    for body in ({}, {"handled": False}, {"handled": "true"}, {"handled": True, "text": "changed"}):
        assert (await shop.patch(path, json=body)).status_code == 422


async def test_message_retention(shop: httpx.AsyncClient) -> None:
    for call_id in ("old-open", "old-handled", "new"):
        await shop.post("/messages", json={**MESSAGE, "call_id": call_id})
    assert DB_URL
    async with await psycopg.AsyncConnection.connect(DB_URL, autocommit=True) as db:
        await db.execute(
            "update messages set created_at = now() - interval '31 days' where call_id like 'old-%'"
        )
        await db.execute("update messages set handled = true where call_id = 'old-handled'")
        assert await delete_expired(db) == (0, 0, 2)
    assert [m["call_id"] for m in (await shop.get("/messages")).json()] == ["new"]


async def test_tools_and_provider_failure_save_messages_in_backend(shop: httpx.AsyncClient) -> None:
    client = HttpShopClient("http://shop", TOKEN, client=shop)
    tools = OrderTools(OrderSession("+919876543210", call_id="call-1"), client)
    content, error = await tools.run("take_message", {"text": "Complaint about yesterday."})
    assert not error and json.loads(content) == {"ok": True}
    tts = FakeTts()
    await conversation(
        FakeLlm([FAIL, FAIL]), FakeStt(["hello", "hello again"]), tts, FakeOut(tts), tools=tools
    ).run(frames("SSS....SSS...."))
    messages = (await shop.get("/messages")).json()
    assert [m["reason"] for m in messages] == ["caller", "agent_failure"]
    assert all(m["call_id"] == "call-1" for m in messages)
    assert "hello again" in messages[1]["text"]


async def test_message_events_include_create_and_handle(live_server: str) -> None:  # noqa: F811
    async with httpx.AsyncClient(
        base_url=live_server, headers={"Authorization": f"Bearer {TOKEN}"}, timeout=3
    ) as client:
        received: asyncio.Queue[tuple[str, dict[str, object]]] = asyncio.Queue()
        ready = asyncio.Event()

        async def listen() -> None:
            async with client.stream("GET", "/orders/events") as response:
                assert response.status_code == 200
                ready.set()
                event = ""
                async for line in response.aiter_lines():
                    if line.startswith("event: "):
                        event = line[7:]
                    elif line.startswith("data: "):
                        await received.put((event, json.loads(line[6:])))

        listener = asyncio.create_task(listen())
        try:
            await asyncio.wait_for(ready.wait(), 1)
            message = (await client.post("/messages", json=MESSAGE)).json()
            event, data = await asyncio.wait_for(received.get(), 1)
            assert event == "message" and data == message
            await client.patch(f"/messages/{message['id']}", json={"handled": True})
            event, data = await asyncio.wait_for(received.get(), 1)
            assert event == "message" and data["handled"] is True
        finally:
            listener.cancel()
            await asyncio.gather(listener, return_exceptions=True)
