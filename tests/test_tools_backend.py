import json
import statistics
import time

import httpx

from bolo.dialogue.order import OrderSession
from bolo.dialogue.tools import HttpShopClient, OrderTools


async def test_tools_against_real_backend_round_trip_under_50ms(shop: httpx.AsyncClient) -> None:
    client = HttpShopClient("http://shop", "test-token", client=shop)
    timings: dict[str, list[float]] = {}

    async def run(t: OrderTools, name: str, **args: object) -> dict[str, object]:
        start = time.perf_counter()
        content, is_error = await t.run(name, args)
        timings.setdefault(name, []).append((time.perf_counter() - start) * 1000)
        assert not is_error, content
        out: dict[str, object] = json.loads(content)
        return out

    for _ in range(10):
        t = OrderTools(OrderSession("+919876543210"), client)
        found = await run(t, "search_catalog", query="paanch kilo aashirvaad atta")
        atta = found["results"][0]  # type: ignore[index]
        assert (atta["name"], atta["size"]) == ("Aashirvaad Atta", "5 kg")
        await run(t, "add_item", product_id=atta["id"], qty=1)
        await run(t, "update_item", product_id=atta["id"], qty=2)
        await run(t, "get_cart")
        await run(t, "start_read_back")
        t.session.caller_turn()
        await run(t, "accept_read_back")
        await run(t, "set_fulfilment", mode="delivery", payment="upi", address="Sector 12")
        done = await run(t, "confirm_order")
        assert done["total_rupees"] == 600

    order = (await shop.get(f"/orders/{done['order_id']}")).json()
    assert order["total_paise"] == 60000 and order["payment"] == "upi"
    assert (await shop.get("/customers/9876543210")).json()["address"] == "Sector 12"
    medians = {name: statistics.median(ms) for name, ms in timings.items()}
    print("tool round-trip medians (ms):", {k: round(v, 1) for k, v in medians.items()})
    assert all(m < 50 for m in medians.values()), medians
