import pytest

from bolo.dialogue.order import (
    CallState,
    Fulfilment,
    OrderDraft,
    OrderSession,
    Product,
    ToolError,
)

TAAZA = Product(1, "Amul Taaza Milk", "500 ml", 2700)
ATTA_1 = Product(11, "Aashirvaad Atta", "1 kg", 6200)
ATTA_5 = Product(12, "Aashirvaad Atta", "5 kg", 30000)
DELIVERY = Fulfilment("delivery", "cash", "Sector 12")


class Shop:
    def __init__(self, fail: bool = False) -> None:
        self.placed: list[OrderDraft] = []
        self.fail = fail

    async def place(self, draft: OrderDraft) -> int:
        if self.fail:
            raise ConnectionError("backend down")
        self.placed.append(draft)
        return 1042


def code(exc: pytest.ExceptionInfo[ToolError]) -> str:
    return exc.value.code


async def test_sample_call_end_to_end() -> None:
    s, shop = OrderSession("+919876543210"), Shop()
    s.add_item(TAAZA, 2)
    s.add_item(ATTA_1, 1)
    s.remove_item(ATTA_1.id)  # "nahi wait, atta paanch kilo kar do"
    s.add_item(ATTA_5, 1)
    assert s.state is CallState.TAKING_ITEMS
    assert [line.product for line in s.start_read_back()] == [TAAZA, ATTA_5]
    assert s.total_paise == 35400
    s.caller_turn()
    s.accept_read_back()
    s.set_fulfilment(DELIVERY)
    assert await s.confirm(shop.place) == 1042
    assert s.state is CallState.CONFIRMED
    assert shop.placed == [OrderDraft("+919876543210", ((1, 2), (12, 1)), DELIVERY, 35400)]
    s.end_call()
    assert s.state is CallState.GOODBYE


async def test_confirm_refused_on_empty_cart() -> None:
    s = OrderSession("+919876543210")
    with pytest.raises(ToolError) as e:
        await s.confirm(Shop().place)
    assert code(e) == "empty_cart"
    with pytest.raises(ToolError) as e:
        s.start_read_back()
    assert code(e) == "empty_cart"


async def test_confirm_refused_without_read_back() -> None:
    s = OrderSession("+919876543210")
    s.add_item(TAAZA, 2)
    s.set_fulfilment(DELIVERY)  # fulfilment early is fine
    with pytest.raises(ToolError) as e:
        await s.confirm(Shop().place)
    assert code(e) == "read_back_required"
    with pytest.raises(ToolError) as e:
        s.accept_read_back()
    assert code(e) == "no_read_back"


async def test_correction_after_read_back_requires_a_new_read_back() -> None:
    s = OrderSession("+919876543210")
    s.add_item(TAAZA, 2)
    s.start_read_back()
    s.caller_turn()
    s.accept_read_back()
    s.update_item(TAAZA.id, 3)  # caller changes their mind after agreeing
    assert s.state is CallState.TAKING_ITEMS
    s.set_fulfilment(DELIVERY)
    with pytest.raises(ToolError) as e:
        await s.confirm(Shop().place)
    assert code(e) == "read_back_required"


async def test_confirm_needs_fulfilment_and_delivery_needs_address() -> None:
    s = OrderSession("+919876543210")
    s.add_item(TAAZA, 1)
    s.start_read_back()
    s.caller_turn()
    s.accept_read_back()
    with pytest.raises(ToolError) as e:
        await s.confirm(Shop().place)
    assert code(e) == "fulfilment_required"
    with pytest.raises(ToolError) as e:
        s.set_fulfilment(Fulfilment("delivery", "upi", "  "))
    assert code(e) == "address_required"
    s.set_fulfilment(Fulfilment("pickup", "upi"))
    assert await s.confirm(Shop().place) == 1042


def test_a_size_change_swaps_the_line_in_place() -> None:
    # BL-28 TS-07: "atta paanch kilo kar do, ek bag" is one 5 kg pack, not five 1 kg packs.
    s = OrderSession("+919876543210")
    s.add_item(ATTA_1, 1)
    s.add_item(TAAZA, 2)
    s.update_item(ATTA_1.id, 1, ATTA_5)
    assert [(pid, ln.product.size, ln.qty) for pid, ln in s.cart.items()] == [
        (ATTA_5.id, "5 kg", 1), (TAAZA.id, "500 ml", 2)]  # fmt: skip
    assert s.total_paise == 30000 + 2 * 2700
    with pytest.raises(ToolError) as e:
        s.update_item(TAAZA.id, 3, ATTA_5)  # that size is already a line
    assert code(e) == "already_in_cart"
    assert s.cart[TAAZA.id].qty == 2  # a refused swap changes nothing
    s.update_item(TAAZA.id, 3, TAAZA)  # same product: just a quantity change
    assert s.cart[TAAZA.id].qty == 3


def test_cart_rules() -> None:
    s = OrderSession("+919876543210")
    s.add_item(TAAZA, 1)
    cases = [
        (lambda: s.add_item(TAAZA, 2), "already_in_cart"),
        (lambda: s.update_item(ATTA_5.id, 2), "not_in_cart"),
        (lambda: s.remove_item(ATTA_5.id), "not_in_cart"),
        (lambda: s.update_item(TAAZA.id, 0), "bad_qty"),
        (lambda: s.add_item(ATTA_5, 101), "bad_qty"),
    ]
    for call, expected in cases:
        with pytest.raises(ToolError) as e:
            call()
        assert code(e) == expected
    assert {pid: line.qty for pid, line in s.cart.items()} == {TAAZA.id: 1}


async def test_backend_failure_keeps_order_open() -> None:
    s = OrderSession("+919876543210")
    s.add_item(TAAZA, 1)
    s.start_read_back()
    s.caller_turn()
    s.accept_read_back()
    s.set_fulfilment(DELIVERY)
    with pytest.raises(ConnectionError):
        await s.confirm(Shop(fail=True).place)
    assert s.state is CallState.FULFILMENT and s.order_id is None
    assert await s.confirm(Shop().place) == 1042


async def test_nothing_changes_after_confirm_or_handoff() -> None:
    s = OrderSession("+919876543210")
    s.add_item(TAAZA, 1)
    s.start_read_back()
    s.caller_turn()
    s.accept_read_back()
    s.set_fulfilment(DELIVERY)
    await s.confirm(Shop().place)
    for call in (lambda: s.add_item(ATTA_5, 1), lambda: s.transfer("x")):
        with pytest.raises(ToolError) as e:
            call()
        assert code(e) == "call_closed"
    with pytest.raises(ToolError):
        await s.confirm(Shop().place)  # no double order

    h = OrderSession("+919876543210")
    h.transfer("caller wants to talk to the shopkeeper")
    assert h.state is CallState.HANDOFF
    with pytest.raises(ToolError):
        h.add_item(TAAZA, 1)


def test_every_refusal_carries_a_hint_for_the_llm() -> None:
    s = OrderSession("+919876543210")
    with pytest.raises(ToolError) as e:
        s.accept_read_back()
    assert e.value.hint and "start_read_back" in e.value.hint


async def test_parallel_calls_during_confirm_are_refused() -> None:
    import asyncio

    s = OrderSession("+919876543210")
    s.add_item(TAAZA, 1)
    s.start_read_back()
    s.caller_turn()
    s.accept_read_back()
    s.set_fulfilment(DELIVERY)
    release = asyncio.Event()
    placed: list[OrderDraft] = []

    async def slow_place(draft: OrderDraft) -> int:
        placed.append(draft)
        await release.wait()
        return 1042

    first = asyncio.create_task(s.confirm(slow_place))
    await asyncio.sleep(0)
    with pytest.raises(ToolError) as e:
        await s.confirm(slow_place)
    assert code(e) == "confirm_in_progress"
    with pytest.raises(ToolError) as e:
        s.update_item(TAAZA.id, 5)
    assert code(e) == "confirm_in_progress"
    release.set()
    assert await first == 1042
    assert len(placed) == 1 and s.cart[TAAZA.id].qty == 1


def test_model_cannot_accept_its_own_read_back() -> None:
    s = OrderSession("+919876543210")
    s.caller_turn()
    s.add_item(TAAZA, 2)
    s.start_read_back()
    with pytest.raises(ToolError) as e:
        s.accept_read_back()  # same reply as the read-back: the caller hasn't answered
    assert code(e) == "await_caller"
    s.caller_turn()  # "haan, sahi hai"
    s.accept_read_back()
    assert s.state is CallState.FULFILMENT


async def test_unrecorded_agreement_gets_a_recovery_hint() -> None:
    s = OrderSession("+919876543210")
    s.add_item(TAAZA, 1)
    s.start_read_back()
    s.caller_turn()  # "haan" - but the model skips accept_read_back
    s.set_fulfilment(DELIVERY)
    with pytest.raises(ToolError) as e:
        await s.confirm(Shop().place)
    assert code(e) == "read_back_not_accepted" and "accept_read_back" in e.value.hint
    s.accept_read_back()
    assert await s.confirm(Shop().place) == 1042
