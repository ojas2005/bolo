import asyncio

import httpx
import pytest

from bolo.dialogue.order import OrderSession
from bolo.dialogue.tools import HttpShopClient, OrderTools


async def body(shop: httpx.AsyncClient) -> dict[str, object]:
    product = (await shop.get("/products")).json()[0]
    return {
        "phone": "9876543210",
        "items": [{"product_id": product["id"], "qty": 1}],
        "fulfilment": "pickup",
        "payment": "cash",
        "ref": "call-retry",
    }


@pytest.mark.parametrize("concurrent", [False, True])
async def test_same_reference_creates_one_order(shop: httpx.AsyncClient, concurrent: bool) -> None:
    order = await body(shop)
    if concurrent:
        first, second = await asyncio.gather(
            shop.post("/orders", json=order), shop.post("/orders", json=order)
        )
    else:
        first = await shop.post("/orders", json=order)
        # A response lost before the agent received it may be retried after stock changes.
        second = await shop.post(
            "/orders", json={**order, "items": [{"product_id": 99999, "qty": 1}]}
        )
    assert first.status_code == second.status_code == 201
    assert first.json() == second.json()
    assert len((await shop.get("/orders")).json()) == 1


async def test_missing_references_still_allow_distinct_orders_and_ref_has_cap(
    shop: httpx.AsyncClient,
) -> None:
    order = await body(shop)
    for ref in ("", "x" * 65):
        assert (await shop.post("/orders", json={**order, "ref": ref})).status_code == 422
    del order["ref"]
    first = await shop.post("/orders", json=order)
    second = await shop.post("/orders", json=order)
    assert first.json()["id"] != second.json()["id"]


async def test_confirm_retry_after_lost_http_response_uses_session_call_id(
    shop: httpx.AsyncClient,
) -> None:
    class LostResponse(HttpShopClient):
        lost = False

        async def place(self, draft):
            order_id = await super().place(draft)
            if not self.lost:
                self.lost = True
                raise httpx.ReadError("response lost after commit")
            return order_id

    client = LostResponse("http://shop", "test-token", client=shop)
    session = OrderSession("+919876543210", call_id="call-lost-response")
    tools = OrderTools(session, client)
    product = (await shop.get("/products")).json()[0]
    await tools.run("add_item", {"product_id": product["id"], "qty": 1})
    await tools.run("start_read_back", {})
    session.caller_turn()
    await tools.run("accept_read_back", {})
    await tools.run("set_fulfilment", {"mode": "pickup", "payment": "cash"})
    _, error = await tools.run("confirm_order", {})
    assert error
    _, error = await tools.run("confirm_order", {})
    assert not error
    orders = (await shop.get("/orders")).json()
    assert len(orders) == 1 and session.order_id == orders[0]["id"]
