import json
from typing import Any

import httpx
import pytest

from bolo.dialogue.order import CallState, OrderDraft, OrderSession, Product
from bolo.dialogue.tools import OrderTools

TAAZA = Product(1, "Amul Taaza Milk", "500 ml", 2700)
ATTA_5 = Product(12, "Aashirvaad Atta", "5 kg", 30000)


class FakeShop:
    def __init__(self, down: bool = False) -> None:
        self.down = down
        self.placed: list[OrderDraft] = []

    async def search(self, query: str) -> dict[str, Any]:
        if self.down:
            raise httpx.ConnectError("down")
        hit = {"id": 1, "name": "Amul Taaza Milk", "size": "500 ml", "price_paise": 2700}
        return {"query": query, "quantity": None, "results": [hit]}

    async def product(self, product_id: int) -> Product | None:
        return {1: TAAZA, 12: ATTA_5}.get(product_id)

    async def place(self, draft: OrderDraft) -> int:
        self.placed.append(draft)
        return 1042


def tools(shop: FakeShop | None = None) -> OrderTools:
    return OrderTools(OrderSession("+919876543210"), shop or FakeShop())


async def call(t: OrderTools, name: str, **args: object) -> tuple[dict[str, Any], bool]:
    content, is_error = await t.run(name, args)
    return json.loads(content), is_error


def test_definitions_have_schemas_for_all_tools() -> None:
    defs = {d["name"]: d for d in tools().definitions}
    assert set(defs) == {
        "search_catalog", "add_item", "update_item", "remove_item", "get_cart",
        "start_read_back", "accept_read_back", "set_fulfilment", "confirm_order",
        "transfer_to_shopkeeper",
    }  # fmt: skip
    assert defs["add_item"]["input_schema"]["required"] == ["product_id", "qty"]
    assert all(d["eager_input_streaming"] for d in defs.values())


async def test_sample_call_through_tools() -> None:
    shop = FakeShop()
    t = tools(shop)
    found, err = await call(t, "search_catalog", query="do packet amul taaza")
    assert not err and found["results"][0] == {
        "id": 1, "name": "Amul Taaza Milk", "size": "500 ml", "price_rupees": 27,
    }  # fmt: skip
    await call(t, "add_item", product_id=1, qty=2)
    cart, _ = await call(t, "add_item", product_id=12, qty=1)
    assert cart["total_rupees"] == 354
    await call(t, "start_read_back")
    t.session.caller_turn()
    await call(t, "accept_read_back")
    await call(t, "set_fulfilment", mode="delivery", payment="cash", address="Sector 12")
    done, err = await call(t, "confirm_order")
    assert not err and done == {"order_id": 1042, "total_rupees": 354}
    assert shop.placed[0].lines == ((1, 2), (12, 1))


async def test_rule_breaks_come_back_as_errors_with_hints() -> None:
    t = tools()
    out, err = await call(t, "confirm_order")
    assert err and out["error"] == "empty_cart" and out["hint"]
    await call(t, "add_item", product_id=1, qty=1)
    out, err = await call(t, "confirm_order")
    assert err and out["error"] == "read_back_required"
    out, err = await call(t, "add_item", product_id=999, qty=1)
    assert err and out["error"] == "unknown_product"


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("add_item", {"product_id": 1}),
        ("add_item", {"product_id": 1, "qty": 0}),
        ("add_item", {"product_id": "atta", "qty": 1}),
        ("set_fulfilment", {"mode": "courier", "payment": "cash"}),
        ("search_catalog", {"query": "atta", "drop": "table"}),
        ("get_cart", "not an object"),
    ],
)
async def test_invalid_input_is_refused_before_running(name: str, args: object) -> None:
    t = tools()
    content, is_error = await t.run(name, args)
    assert is_error and json.loads(content)["error"] == "invalid_input"
    assert t.session.cart == {}


async def test_unknown_tool_and_backend_down() -> None:
    out, err = await call(tools(), "delete_everything")
    assert err and out["error"] == "unknown_tool"
    out, err = await call(tools(FakeShop(down=True)), "search_catalog", query="atta")
    assert err and out["error"] == "backend_unavailable"


async def test_transfer() -> None:
    t = tools()
    out, err = await call(t, "transfer_to_shopkeeper", reason="wants credit")
    assert not err and t.session.state is CallState.HANDOFF


async def test_rejected_order_is_not_reported_as_an_outage() -> None:
    class RejectingShop(FakeShop):
        async def place(self, draft: OrderDraft) -> int:
            req = httpx.Request("POST", "http://shop/orders")
            resp = httpx.Response(
                422, json={"detail": "unknown or out-of-stock products: [12]"}, request=req
            )
            raise httpx.HTTPStatusError("422", request=req, response=resp)

    t = tools(RejectingShop())
    await call(t, "add_item", product_id=12, qty=1)
    await call(t, "start_read_back")
    t.session.caller_turn()
    await call(t, "accept_read_back")
    await call(t, "set_fulfilment", mode="pickup", payment="cash")
    out, err = await call(t, "confirm_order")
    assert err and out["error"] == "order_rejected" and "out-of-stock" in out["hint"]
    assert t.session.state is CallState.FULFILMENT  # still fixable and retryable


async def test_state_note_carries_cart_between_turns() -> None:
    t = tools()
    assert t.state_note() == "[order: step greeting; cart empty]"
    await call(t, "add_item", product_id=1, qty=2)
    await call(t, "set_fulfilment", mode="pickup", payment="upi")
    assert t.state_note() == (
        "[order: step taking_items; cart 1 Amul Taaza Milk 500 ml x2; total 54 rupaye;"
        " fulfilment pickup upi]"
    )
