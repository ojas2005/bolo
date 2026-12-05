import re
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from psycopg import AsyncConnection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool
from pydantic import AfterValidator, BaseModel, Field

from bolo.config import Settings
from bolo.shop.db import init_db
from bolo.shop.search import parse, quantity_in_base, size_in_base

OrderStatus = Literal["confirmed", "packed", "delivered", "cancelled"]


def _indian_mobile(v: str) -> str:
    m = re.fullmatch(r"(?:\+?91)?([6-9]\d{9})", re.sub(r"[\s-]", "", v))
    if not m:
        raise ValueError("expected a 10-digit Indian mobile number")
    return "+91" + m.group(1)


Phone = Annotated[str, AfterValidator(_indian_mobile)]


class Product(BaseModel):
    id: int
    name: str
    brand: str | None
    category: str
    size: str
    price_paise: int
    in_stock: bool


class SearchHit(Product):
    score: float


class SearchQuantity(BaseModel):
    amount: float
    unit: str | None


class SearchResult(BaseModel):
    query: str
    quantity: SearchQuantity | None
    results: list[SearchHit]


class CustomerIn(BaseModel):
    name: str | None = Field(default=None, max_length=100)
    address: str | None = Field(default=None, max_length=500)


class Customer(CustomerIn):
    id: int
    phone: str


class OrderItemIn(BaseModel):
    product_id: int
    qty: int = Field(gt=0, le=100)


class OrderIn(BaseModel):
    phone: Phone
    items: list[OrderItemIn] = Field(min_length=1, max_length=50)
    fulfilment: Literal["delivery", "pickup"]
    payment: Literal["cash", "upi"]


class OrderItem(BaseModel):
    product_id: int
    name: str
    size: str
    qty: int
    price_paise: int


class Order(BaseModel):
    id: int
    phone: str
    status: OrderStatus
    fulfilment: str
    payment: str
    total_paise: int
    created_at: datetime
    items: list[OrderItem]


def create_app(database_url: str | None = None, api_token: str | None = None) -> FastAPI:
    settings = Settings()
    token = api_token or (
        settings.shop_api_token.get_secret_value() if settings.shop_api_token else None
    )
    bearer = HTTPBearer()

    def require_token(
        creds: Annotated[HTTPAuthorizationCredentials, Depends(bearer)],
    ) -> None:
        if token is None or not secrets.compare_digest(creds.credentials, token):
            raise HTTPException(401, "invalid token")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if not token:
            raise RuntimeError("BOLO_SHOP_API_TOKEN must be set: the shop API holds personal data")
        url = database_url or settings.database_url
        async with AsyncConnectionPool(
            url, connection_class=AsyncConnection[DictRow], kwargs={"row_factory": dict_row}
        ) as pool:
            async with pool.connection() as conn:
                await init_db(conn)
            app.state.pool = pool
            yield

    app = FastAPI(title="Bolo shop", lifespan=lifespan, dependencies=[Depends(require_token)])

    async def conn(request: Request) -> AsyncIterator[AsyncConnection[dict[str, Any]]]:
        async with request.app.state.pool.connection() as c:
            yield c

    Conn = Annotated[AsyncConnection[dict[str, Any]], Depends(conn)]

    @app.get("/products")
    async def list_products(db: Conn, category: str | None = None) -> list[Product]:
        cur = await db.execute(
            "select * from products where %(c)s::text is null or category = %(c)s order by id",
            {"c": category},
        )
        return [Product.model_validate(r) for r in await cur.fetchall()]

    @app.get("/products/search")
    async def search_products(
        db: Conn, q: Annotated[str, Query(min_length=1, max_length=200)], limit: int = 5
    ) -> SearchResult:
        parsed = parse(q)
        cur = await db.execute(
            "select *, 1 - (%(q)s <<-> search_terms) as score from products"
            " where in_stock order by %(q)s <<-> search_terms, id limit 20",
            {"q": parsed.text or q},
        )
        rows = await cur.fetchall()
        want = quantity_in_base(parsed.quantity) if parsed.quantity else None
        for r in rows:
            # "paanch kilo atta": prefer the 5 kg pack among equally good name matches.
            if want and size_in_base(r["size"]) == want:
                r["score"] += 0.05
        rows.sort(key=lambda r: -r["score"])
        qty = parsed.quantity
        return SearchResult(
            query=parsed.text,
            quantity=SearchQuantity(amount=qty.amount, unit=qty.unit) if qty else None,
            results=[SearchHit(**r) for r in rows[: max(1, min(limit, 20))]],
        )

    @app.get("/products/{product_id}")
    async def get_product(db: Conn, product_id: int) -> Product:
        cur = await db.execute("select * from products where id = %s", (product_id,))
        if not (row := await cur.fetchone()):
            raise HTTPException(404, "product not found")
        return Product.model_validate(row)

    @app.put("/customers/{phone}")
    async def upsert_customer(db: Conn, phone: Phone, body: CustomerIn) -> Customer:
        cur = await db.execute(
            "insert into customers (phone, name, address) values (%s, %s, %s)"
            " on conflict (phone) do update set"
            " name = coalesce(excluded.name, customers.name),"
            " address = coalesce(excluded.address, customers.address)"
            " returning *",
            (phone, body.name, body.address),
        )
        row = await cur.fetchone()
        assert row is not None
        return Customer(**row)

    @app.get("/customers/{phone}")
    async def get_customer(db: Conn, phone: Phone) -> Customer:
        cur = await db.execute("select * from customers where phone = %s", (phone,))
        if not (row := await cur.fetchone()):
            raise HTTPException(404, "customer not found")
        return Customer(**row)

    @app.post("/orders", status_code=201)
    async def create_order(db: Conn, body: OrderIn) -> Order:
        ids = [i.product_id for i in body.items]
        if len(set(ids)) != len(ids):
            raise HTTPException(422, "each product may appear once; set its qty instead")
        async with db.transaction():
            cur = await db.execute(
                "select id, price_paise from products where id = any(%s) and in_stock", (ids,)
            )
            prices = {r["id"]: r["price_paise"] for r in await cur.fetchall()}
            if missing := [i for i in ids if i not in prices]:
                raise HTTPException(422, f"unknown or out-of-stock products: {missing}")
            total = sum(prices[i.product_id] * i.qty for i in body.items)
            cur = await db.execute(
                "insert into customers (phone) values (%s)"
                " on conflict (phone) do update set phone = excluded.phone returning id",
                (body.phone,),
            )
            cust = await cur.fetchone()
            assert cust is not None
            cur = await db.execute(
                "insert into orders (customer_id, fulfilment, payment, total_paise)"
                " values (%s, %s, %s, %s) returning id",
                (cust["id"], body.fulfilment, body.payment, total),
            )
            order = await cur.fetchone()
            assert order is not None
            async with db.cursor() as c:
                await c.executemany(
                    "insert into order_items (order_id, product_id, qty, price_paise)"
                    " values (%s, %s, %s, %s)",
                    [(order["id"], i.product_id, i.qty, prices[i.product_id]) for i in body.items],
                )
        return await _get_order(db, order["id"])

    @app.get("/orders/{order_id}")
    async def get_order(db: Conn, order_id: int) -> Order:
        return await _get_order(db, order_id)

    @app.get("/orders")
    async def list_orders(db: Conn, status: OrderStatus | None = None) -> list[Order]:
        cur = await db.execute(
            "select id from orders where %(s)s::text is null or status = %(s)s"
            " order by id desc limit 100",
            {"s": status},
        )
        return await _get_orders(db, [r["id"] for r in await cur.fetchall()])

    return app


async def _get_order(db: AsyncConnection[dict[str, Any]], order_id: int) -> Order:
    if not (orders := await _get_orders(db, [order_id])):
        raise HTTPException(404, "order not found")
    return orders[0]


async def _get_orders(db: AsyncConnection[dict[str, Any]], ids: list[int]) -> list[Order]:
    """Orders with their items in two queries, returned in the order of `ids`."""
    cur = await db.execute(
        "select o.*, c.phone from orders o join customers c on c.id = o.customer_id"
        " where o.id = any(%s)",
        (ids,),
    )
    rows = {r["id"]: r for r in await cur.fetchall()}
    cur = await db.execute(
        "select i.order_id, i.product_id, p.name, p.size, i.qty, i.price_paise"
        " from order_items i join products p on p.id = i.product_id"
        " where i.order_id = any(%s) order by p.name",
        (ids,),
    )
    items: dict[int, list[OrderItem]] = {}
    for r in await cur.fetchall():
        items.setdefault(r.pop("order_id"), []).append(OrderItem(**r))
    fields = [k for k in Order.model_fields if k != "items"]
    return [
        Order(**{k: rows[i][k] for k in fields}, items=items.get(i, [])) for i in ids if i in rows
    ]


app = create_app()
