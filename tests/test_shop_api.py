import httpx


async def _id(shop: httpx.AsyncClient, name: str, size: str) -> int:
    products = (await shop.get("/products")).json()
    return next(p["id"] for p in products if p["name"] == name and p["size"] == size)


async def test_catalog_seeded_with_100_items(shop: httpx.AsyncClient) -> None:
    products = (await shop.get("/products")).json()
    assert len(products) == 100
    dairy = (await shop.get("/products", params={"category": "Dairy"})).json()
    assert dairy and all(p["category"] == "Dairy" for p in dairy)
    assert (await shop.get(f"/products/{products[0]['id']}")).status_code == 200
    assert (await shop.get("/products/99999")).status_code == 404


async def test_customer_upsert_normalises_phone(shop: httpx.AsyncClient) -> None:
    r = await shop.put("/customers/98765 43210", json={"name": "Ravi", "address": "Sector 12"})
    assert r.status_code == 200 and r.json()["phone"] == "+919876543210"
    r = await shop.put("/customers/+919876543210", json={"address": "Sector 14"})
    assert r.json()["name"] == "Ravi" and r.json()["address"] == "Sector 14"
    assert (await shop.get("/customers/9876543210")).json()["address"] == "Sector 14"
    assert (await shop.get("/customers/12345")).status_code == 422
    assert (await shop.get("/customers/9000000000")).status_code == 404


async def test_sample_call_order_totals_354(shop: httpx.AsyncClient) -> None:
    taaza = await _id(shop, "Amul Taaza Milk", "500 ml")
    atta = await _id(shop, "Aashirvaad Atta", "5 kg")
    r = await shop.post(
        "/orders",
        json={
            "phone": "9876543210",
            "items": [{"product_id": taaza, "qty": 2}, {"product_id": atta, "qty": 1}],
            "fulfilment": "delivery",
            "payment": "cash",
        },
    )
    assert r.status_code == 201, r.text
    order = r.json()
    assert order["id"] >= 1001
    assert order["total_paise"] == 35400
    assert order["status"] == "confirmed"
    assert {i["product_id"]: i["qty"] for i in order["items"]} == {taaza: 2, atta: 1}
    assert (await shop.get(f"/orders/{order['id']}")).json() == order
    listed = (await shop.get("/orders", params={"status": "confirmed"})).json()
    assert [o["id"] for o in listed] == [order["id"]]


async def test_order_validation(shop: httpx.AsyncClient) -> None:
    base = {"phone": "9876543210", "fulfilment": "pickup", "payment": "upi"}
    taaza = await _id(shop, "Amul Taaza Milk", "500 ml")
    bad = [
        {**base, "items": []},
        {**base, "items": [{"product_id": taaza, "qty": 0}]},
        {**base, "items": [{"product_id": 99999, "qty": 1}]},
        {**base, "items": [{"product_id": taaza, "qty": 1}, {"product_id": taaza, "qty": 2}]},
        {**base, "phone": "555", "items": [{"product_id": taaza, "qty": 1}]},
        {**base, "payment": "card", "items": [{"product_id": taaza, "qty": 1}]},
    ]
    for body in bad:
        assert (await shop.post("/orders", json=body)).status_code == 422, body
    assert (await shop.get("/orders")).json() == []
    assert (await shop.get("/orders/1001")).status_code == 404


async def test_requires_bearer_token(shop: httpx.AsyncClient) -> None:
    assert (await shop.get("/orders", headers={"Authorization": "Bearer wrong"})).status_code == 401
    del shop.headers["Authorization"]
    assert (await shop.get("/customers/9876543210")).status_code in (401, 403)


async def test_list_orders_newest_first_with_items(shop: httpx.AsyncClient) -> None:
    taaza = await _id(shop, "Amul Taaza Milk", "500 ml")
    body = {"phone": "9876543210", "fulfilment": "pickup", "payment": "upi"}
    ids = []
    for qty in (1, 2, 3):
        r = await shop.post("/orders", json={**body, "items": [{"product_id": taaza, "qty": qty}]})
        ids.append(r.json()["id"])
    listed = (await shop.get("/orders")).json()
    assert [o["id"] for o in listed] == ids[::-1]
    assert [o["items"][0]["qty"] for o in listed] == [3, 2, 1]
