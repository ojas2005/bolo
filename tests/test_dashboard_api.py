import asyncio
import json
import socket
import time
from collections.abc import AsyncIterator

import httpx
import psycopg
import pytest
import uvicorn

from bolo.shop.app import create_app
from tests.conftest import DB_URL, TOKEN


async def _order(shop: httpx.AsyncClient) -> dict[str, object]:
    products = (await shop.get("/products")).json()
    pid = next(p["id"] for p in products if p["name"] == "Amul Taaza Milk")
    body = {"phone": "9876543210", "items": [{"product_id": pid, "qty": 2}],
            "fulfilment": "pickup", "payment": "cash"}  # fmt: skip
    r = await shop.post("/orders", json=body)
    assert r.status_code == 201
    order: dict[str, object] = r.json()
    return order


async def test_status_moves_forward_only(shop: httpx.AsyncClient) -> None:
    oid = (await _order(shop))["id"]
    assert (await shop.patch(f"/orders/{oid}", json={"status": "packed"})).json()[
        "status"
    ] == "packed"
    assert (await shop.patch(f"/orders/{oid}", json={"status": "delivered"})).status_code == 200
    assert (await shop.patch(f"/orders/{oid}", json={"status": "packed"})).status_code == 409
    assert (await shop.patch(f"/orders/{oid}", json={"status": "cancelled"})).status_code == 409
    assert (await shop.patch(f"/orders/{oid}", json={"status": "lost"})).status_code == 422
    assert (await shop.patch("/orders/99999", json={"status": "packed"})).status_code == 404


async def test_cookie_login_for_the_browser(shop: httpx.AsyncClient) -> None:
    anon = httpx.AsyncClient(transport=shop._transport, base_url="http://shop")
    assert (await anon.get("/orders")).status_code == 401
    assert (await anon.post("/auth/login", json={"token": "wrong"})).status_code == 401
    r = await anon.post("/auth/login", json={"token": TOKEN})
    assert r.status_code == 204
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie
    assert (await anon.get("/orders")).status_code == 200  # cookie only, no bearer
    session = anon.cookies["bolo_dashboard"]
    assert session != TOKEN
    fresh = httpx.AsyncClient(transport=shop._transport, base_url="http://shop")  # no cookies
    replay = await fresh.get("/orders", headers={"Authorization": f"Bearer {session}"})
    assert replay.status_code == 401  # the cookie value is not a bearer token
    await anon.post("/auth/logout")
    assert (await anon.get("/orders")).status_code == 401


async def test_dashboard_page_is_public_but_data_is_not(shop: httpx.AsyncClient) -> None:
    anon = httpx.AsyncClient(transport=shop._transport, base_url="http://shop")
    r = await anon.get("/dashboard/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert (await anon.get("/orders/events")).status_code == 401


@pytest.fixture
async def live_server() -> AsyncIterator[str]:
    """The shop on a real port: the ASGI test transport buffers streams, so SSE needs this."""
    if not DB_URL:
        pytest.skip("set BOLO_TEST_DATABASE_URL to run database tests")
    async with await psycopg.AsyncConnection.connect(DB_URL, autocommit=True) as c:
        await c.execute(
            "drop table if exists turn_traces, order_items, orders, customers, products cascade"
        )
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(create_app(DB_URL, api_token=TOKEN), port=port, log_level="warning")
    )
    task = asyncio.create_task(server.serve())
    while not server.started:  # noqa: ASYNC110 - uvicorn exposes a flag, not an event
        await asyncio.sleep(0.01)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    await task


async def test_confirmed_order_reaches_the_dashboard_within_1s(live_server: str) -> None:
    headers = {"Authorization": f"Bearer {TOKEN}"}
    async with httpx.AsyncClient(base_url=live_server, headers=headers, timeout=5) as client:
        events: asyncio.Queue[tuple[float, dict[str, object]]] = asyncio.Queue()

        async def listen() -> None:
            async with client.stream("GET", "/orders/events") as r:
                assert r.status_code == 200
                async for line in r.aiter_lines():
                    if line.startswith("data: "):
                        await events.put((time.perf_counter(), json.loads(line[6:])))

        listener = asyncio.create_task(listen())
        await asyncio.sleep(0.2)  # let the stream subscribe
        sent = time.perf_counter()
        order = await _order(client)
        at, event = await asyncio.wait_for(events.get(), timeout=1)
        assert event["id"] == order["id"] and event["status"] == "confirmed"
        print(f"order {order['id']} on the dashboard stream {1000 * (at - sent):.0f} ms after POST")
        assert at - sent < 1

        await client.patch(f"/orders/{order['id']}", json={"status": "packed"})
        _, event = await asyncio.wait_for(events.get(), timeout=1)
        assert event["status"] == "packed"
        listener.cancel()
