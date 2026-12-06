import asyncio
import hashlib
import hmac
import re
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Cookie, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.sse import EventSourceResponse, ServerSentEvent
from fastapi.staticfiles import StaticFiles
from psycopg import AsyncConnection
from psycopg.rows import DictRow, dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool
from pydantic import AfterValidator, BaseModel, Field, model_validator

from bolo.config import Settings
from bolo.livekit import room_token
from bolo.observability.trace import Stage, summarize
from bolo.shop.db import init_db
from bolo.shop.events import OrderEvents
from bolo.shop.retention import retention_loop
from bolo.shop.search import parse, quantity_in_base, size_in_base

OrderStatus = Literal["confirmed", "packed", "delivered", "cancelled"]
# Allowed status changes from the dashboard; delivered and cancelled are final.
NEXT_STATUS: dict[str, set[str]] = {
    "confirmed": {"packed", "cancelled"},
    "packed": {"delivered", "cancelled"},
}
DASHBOARD_COOKIE = "bolo_dashboard"
DASHBOARD_DIR = Path(__file__).parent / "dashboard"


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
    ref: str | None = Field(default=None, min_length=1, max_length=64)
    phone: Phone
    items: list[OrderItemIn] = Field(min_length=1, max_length=50)
    fulfilment: Literal["delivery", "pickup"]
    payment: Literal["cash", "upi"]


class MessageIn(BaseModel, extra="forbid"):
    call_id: str = Field(min_length=1, max_length=64)
    phone: Annotated[Phone, Field(max_length=32)]
    text: str = Field(min_length=1, max_length=500, pattern=r"\S")
    reason: Literal["caller", "agent_failure"]


class Message(MessageIn):
    id: int
    created_at: datetime
    handled: bool


class HandledIn(BaseModel, extra="forbid"):
    handled: Literal[True]


class StatusIn(BaseModel):
    status: OrderStatus


class LoginIn(BaseModel):
    token: str = Field(max_length=200)


class LiveKitIn(BaseModel, extra="forbid"):
    room: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


class LiveKitToken(BaseModel):
    url: str
    token: str
    room: str
    identity: str


class TraceIn(BaseModel):
    call_id: str = Field(min_length=1, max_length=64)
    turn_no: int = Field(ge=0, le=10_000)
    interrupted: bool = False
    # ms since speech_end; a few stages can start before it (preemptive generation).
    # At least two stages, or the trace yields no span and only inflates the sample count.
    marks: Annotated[
        dict[Stage, Annotated[float, Field(ge=-60_000, le=600_000)]], Field(min_length=2)
    ]


class TranscriptTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class CallIn(BaseModel):
    call_id: str = Field(min_length=1, max_length=64)
    started_at: datetime
    ended_at: datetime
    notice_played: bool
    order_id: int | None = None
    transcript: list[TranscriptTurn] = Field(max_length=400)

    @model_validator(mode="after")
    def _ordered(self) -> "CallIn":
        if self.started_at.tzinfo is None or self.ended_at.tzinfo is None:
            raise ValueError("timestamps need a timezone")
        if self.ended_at < self.started_at:
            raise ValueError("ended_at is before started_at")
        return self


class SpanSummary(BaseModel):
    span: str
    budget_ms: int | None
    n: int
    p50: float | None
    p90: float | None


class LatencySummary(BaseModel):
    traces: int
    interrupted: int
    spans: list[SpanSummary]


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


def create_app(
    database_url: str | None = None, api_token: str | None = None, retention_every: float = 3600
) -> FastAPI:
    settings = Settings()
    token = api_token or (
        settings.shop_api_token.get_secret_value() if settings.shop_api_token else None
    )
    bearer = HTTPBearer(auto_error=False)
    events = OrderEvents()

    def valid(candidate: str | None) -> bool:
        return bool(token and candidate and secrets.compare_digest(candidate, token))

    def session_value() -> str:
        # Derived from the token, so a leaked cookie can't be replayed as a bearer token.
        assert token
        return hmac.new(token.encode(), b"bolo-dashboard-session", hashlib.sha256).hexdigest()

    def valid_session(cookie: str | None) -> bool:
        return bool(token and cookie and secrets.compare_digest(cookie, session_value()))

    def require_token(
        creds: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
        bolo_dashboard: Annotated[str | None, Cookie()] = None,
    ) -> None:
        # Bearer for the agent; an HttpOnly cookie for the browser, where EventSource
        # can't send headers.
        if not (valid(creds.credentials if creds else None) or valid_session(bolo_dashboard)):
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
            retention = asyncio.create_task(retention_loop(pool, retention_every))
            try:
                yield
            finally:
                retention.cancel()
                await asyncio.gather(retention, return_exceptions=True)

    app = FastAPI(title="Bolo shop", lifespan=lifespan)
    api = APIRouter(dependencies=[Depends(require_token)])

    @api.post("/livekit/token")
    async def livekit_token(body: LiveKitIn, response: Response) -> LiveKitToken:
        identity = "caller-" + secrets.token_hex(16)
        try:
            url, access_token = room_token(settings, body.room, identity)
        except ValueError as exc:
            raise HTTPException(503, str(exc)) from exc
        response.headers["Cache-Control"] = "no-store"
        return LiveKitToken(url=url, token=access_token, room=body.room, identity=identity)

    @app.post("/auth/login", status_code=204)
    async def login(body: LoginIn, request: Request, response: Response) -> None:
        if not valid(body.token):
            raise HTTPException(401, "invalid token")
        response.set_cookie(
            DASHBOARD_COOKIE,
            session_value(),
            httponly=True,
            samesite="strict",  # also the CSRF guard for the cookie-authenticated PATCH
            secure=request.url.scheme == "https",
            max_age=12 * 3600,
        )

    @app.post("/auth/logout", status_code=204)
    async def logout(response: Response) -> None:
        response.delete_cookie(DASHBOARD_COOKIE)

    async def conn(request: Request) -> AsyncIterator[AsyncConnection[dict[str, Any]]]:
        async with request.app.state.pool.connection() as c:
            yield c

    Conn = Annotated[AsyncConnection[dict[str, Any]], Depends(conn)]

    @api.get("/products")
    async def list_products(db: Conn, category: str | None = None) -> list[Product]:
        cur = await db.execute(
            "select * from products where %(c)s::text is null or category = %(c)s order by id",
            {"c": category},
        )
        return [Product.model_validate(r) for r in await cur.fetchall()]

    @api.get("/products/search")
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

    @api.get("/products/{product_id}")
    async def get_product(db: Conn, product_id: int) -> Product:
        cur = await db.execute("select * from products where id = %s", (product_id,))
        if not (row := await cur.fetchone()):
            raise HTTPException(404, "product not found")
        return Product.model_validate(row)

    @api.put("/customers/{phone}")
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

    @api.get("/customers/{phone}")
    async def get_customer(db: Conn, phone: Phone) -> Customer:
        cur = await db.execute("select * from customers where phone = %s", (phone,))
        if not (row := await cur.fetchone()):
            raise HTTPException(404, "customer not found")
        return Customer(**row)

    @api.post("/orders", status_code=201)
    async def create_order(db: Conn, body: OrderIn) -> Order:
        ids = [i.product_id for i in body.items]
        if len(set(ids)) != len(ids):
            raise HTTPException(422, "each product may appear once; set its qty instead")
        async with db.transaction():
            if body.ref is not None:
                # Serialize retries of the same reference, including simultaneous requests.
                await db.execute(
                    "select pg_advisory_xact_lock(hashtextextended(%s, 0))", (body.ref,)
                )
                cur = await db.execute("select id from orders where ref = %s", (body.ref,))
                if existing := await cur.fetchone():
                    return await _get_order(db, existing["id"])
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
                "insert into orders (customer_id, fulfilment, payment, total_paise, ref)"
                " values (%s, %s, %s, %s, %s) returning id",
                (cust["id"], body.fulfilment, body.payment, total, body.ref),
            )
            order = await cur.fetchone()
            assert order is not None
            async with db.cursor() as c:
                await c.executemany(
                    "insert into order_items (order_id, product_id, qty, price_paise)"
                    " values (%s, %s, %s, %s)",
                    [(order["id"], i.product_id, i.qty, prices[i.product_id]) for i in body.items],
                )
        events.publish(order["id"])
        return await _get_order(db, order["id"])

    @api.post("/messages", status_code=201)
    async def leave_message(db: Conn, body: MessageIn) -> Message:
        async with db.transaction():
            cur = await db.execute(
                "insert into messages (call_id, phone, text, reason) values (%s, %s, %s, %s)"
                " returning *",
                (body.call_id, body.phone, body.text, body.reason),
            )
            row = await cur.fetchone()
            assert row is not None
        message = Message.model_validate(row)
        events.publish(message.id, "message")
        return message

    @api.get("/messages")
    async def list_messages(db: Conn, handled: bool = False) -> list[Message]:
        cur = await db.execute("select * from messages where handled = %s order by id", (handled,))
        return [Message.model_validate(r) for r in await cur.fetchall()]

    @api.patch("/messages/{message_id}")
    async def handle_message(db: Conn, message_id: int, body: HandledIn) -> Message:
        async with db.transaction():
            cur = await db.execute(
                "update messages set handled = %s where id = %s returning *",
                (body.handled, message_id),
            )
            if not (row := await cur.fetchone()):
                raise HTTPException(404, "message not found")
        events.publish(message_id, "message")
        return Message.model_validate(row)

    @api.get("/orders/events", response_class=EventSourceResponse)
    async def order_events(request: Request) -> AsyncIterator[ServerSentEvent]:
        """Full `order` and `message` events each time a record is created or changes.
        Clients reload orders and unhandled messages after a reconnect."""
        async with events.subscribe() as changed:
            while True:
                kind, record_id = await changed.get()
                async with request.app.state.pool.connection() as db:
                    if kind == "message":
                        cur = await db.execute("select * from messages where id = %s", (record_id,))
                        if not (row := await cur.fetchone()):
                            continue  # retention may have removed an old handled message
                        data: Order | Message = Message.model_validate(row)
                    else:
                        data = await _get_order(db, record_id)
                yield ServerSentEvent(event=kind, id=f"{kind}-{record_id}", data=data)

    @api.patch("/orders/{order_id}")
    async def set_status(db: Conn, order_id: int, body: StatusIn) -> Order:
        async with db.transaction():
            cur = await db.execute(
                "select status from orders where id = %s for update", (order_id,)
            )
            if not (row := await cur.fetchone()):
                raise HTTPException(404, "order not found")
            if body.status not in NEXT_STATUS.get(row["status"], set()):
                raise HTTPException(409, f"can't go from {row['status']} to {body.status}")
            await db.execute("update orders set status = %s where id = %s", (body.status, order_id))
        events.publish(order_id)
        return await _get_order(db, order_id)

    @api.post("/traces", status_code=204)
    async def record_trace(db: Conn, body: TraceIn) -> None:
        await db.execute(
            "insert into turn_traces (call_id, turn_no, interrupted, marks)"
            " values (%s, %s, %s, %s)",
            (body.call_id, body.turn_no, body.interrupted, Jsonb(body.marks)),
        )

    @api.post("/calls", status_code=204)
    async def record_call(db: Conn, body: CallIn) -> None:
        """The agent saves a finished call. Re-sending the same call_id replaces it."""
        await db.execute(
            "insert into calls (id, started_at, ended_at, notice_played, order_id, transcript)"
            " values (%s, %s, %s, %s, %s, %s)"
            " on conflict (id) do update set started_at = excluded.started_at,"
            " ended_at = excluded.ended_at, notice_played = excluded.notice_played,"
            " order_id = excluded.order_id, transcript = excluded.transcript",
            (
                body.call_id, body.started_at, body.ended_at, body.notice_played,
                body.order_id, Jsonb([t.model_dump() for t in body.transcript]),
            ),
        )  # fmt: skip

    @api.get("/latency")
    async def latency(
        db: Conn, limit: Annotated[int, Query(ge=1, le=5000)] = 500
    ) -> LatencySummary:
        """p50/p90 per pipeline span over the most recent `limit` turns."""
        cur = await db.execute(
            "select interrupted, marks from turn_traces order by id desc limit %s", (limit,)
        )
        rows = await cur.fetchall()
        return LatencySummary(
            traces=len(rows),
            interrupted=sum(r["interrupted"] for r in rows),
            spans=[SpanSummary.model_validate(s) for s in summarize([r["marks"] for r in rows])],
        )

    @api.get("/orders/{order_id}")
    async def get_order(db: Conn, order_id: int) -> Order:
        return await _get_order(db, order_id)

    @api.get("/orders")
    async def list_orders(db: Conn, status: OrderStatus | None = None) -> list[Order]:
        cur = await db.execute(
            "select id from orders where %(s)s::text is null or status = %(s)s"
            " order by id desc limit 100",
            {"s": status},
        )
        return await _get_orders(db, [r["id"] for r in await cur.fetchall()])

    app.include_router(api)
    app.mount("/dashboard", StaticFiles(directory=DASHBOARD_DIR, html=True), name="dashboard")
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
