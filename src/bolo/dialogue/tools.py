"""The ordering tools the LLM calls, backed by the order state machine and the shop API."""

import json
import re
from collections.abc import Sequence
from datetime import datetime
from typing import Any, Literal, Protocol

import httpx
from pydantic import BaseModel, Field, ValidationError

from bolo.dialogue.order import (
    CallState,
    Fulfilment,
    OrderDraft,
    OrderSession,
    Product,
    ToolError,
)
from bolo.llm.base import ChatTurn


class ShopClient(Protocol):
    async def search(self, query: str) -> dict[str, Any]: ...
    async def product(self, product_id: int) -> Product | None: ...
    async def place(self, draft: OrderDraft) -> int: ...
    async def leave_message(
        self, call_id: str, phone: str, text: str, reason: Literal["caller", "agent_failure"]
    ) -> None: ...


class HttpShopClient:
    """Talks to the shop backend (bolo.shop.app) with its bearer token."""

    def __init__(self, base_url: str, token: str, client: httpx.AsyncClient | None = None):
        self._http = client or httpx.AsyncClient(base_url=base_url, timeout=2.0)
        self._http.headers["Authorization"] = f"Bearer {token}"

    async def aclose(self) -> None:
        await self._http.aclose()

    async def search(self, query: str) -> dict[str, Any]:
        r = await self._http.get("/products/search", params={"q": query})
        r.raise_for_status()
        body: dict[str, Any] = r.json()
        return body

    async def products(self) -> list[dict[str, Any]]:
        """The whole catalog, e.g. for STT keyterms."""
        r = await self._http.get("/products")
        r.raise_for_status()
        body: list[dict[str, Any]] = r.json()
        return body

    async def product(self, product_id: int) -> Product | None:
        r = await self._http.get(f"/products/{product_id}")
        if r.status_code == 404:
            return None
        r.raise_for_status()
        p = r.json()
        if not p["in_stock"]:
            return None
        return Product(p["id"], p["name"], p["size"], p["price_paise"])

    async def place(self, draft: OrderDraft) -> int:
        f = draft.fulfilment
        if f.address:
            r = await self._http.put(f"/customers/{draft.phone}", json={"address": f.address})
            r.raise_for_status()
        r = await self._http.post(
            "/orders",
            json={
                "phone": draft.phone,
                "ref": draft.ref,
                "items": [{"product_id": p, "qty": q} for p, q in draft.lines],
                "fulfilment": f.mode,
                "payment": f.payment,
            },
        )
        r.raise_for_status()
        order_id: int = r.json()["id"]
        return order_id

    async def leave_message(
        self,
        call_id: str,
        phone: str,
        text: str,
        reason: Literal["caller", "agent_failure"] = "caller",
    ) -> None:
        r = await self._http.post(
            "/messages", json={"call_id": call_id, "phone": phone, "text": text, "reason": reason}
        )
        r.raise_for_status()

    async def record_call(
        self,
        call_id: str,
        started_at: datetime,
        ended_at: datetime,
        transcript: Sequence[ChatTurn],
        notice_played: bool,
        order_id: int | None = None,
    ) -> None:
        """Saves a finished call; the backend deletes it after 30 days (BL-31)."""
        r = await self._http.post(
            "/calls",
            json={
                "call_id": call_id,
                "started_at": started_at.isoformat(),
                "ended_at": ended_at.isoformat(),
                "notice_played": notice_played,
                "order_id": order_id,
                "transcript": list(transcript),
            },
        )
        r.raise_for_status()


# --- tool inputs --------------------------------------------------------------------------------


class _In(BaseModel, extra="forbid"):
    pass


class SearchCatalog(_In):
    query: str = Field(min_length=1, max_length=200, description="What the caller asked for")


class AddItem(_In):
    product_id: int
    qty: int = Field(ge=1, le=100, description="Number of packs")


class UpdateItem(_In):
    product_id: int
    qty: int = Field(ge=1, le=100, description="Number of packs")
    new_product_id: int | None = Field(
        default=None, description="Another size of the same item, to swap this line to"
    )


class RemoveItem(_In):
    product_id: int


class SetFulfilment(_In):
    mode: Literal["delivery", "pickup"]
    payment: Literal["cash", "upi"] = Field(description="Paid on delivery or pickup")
    address: str | None = Field(
        default=None, max_length=500, description="Only the address, e.g. 'House 12 Sector 14'"
    )


class TakeMessage(_In):
    text: str = Field(min_length=1, max_length=500, pattern=r"\S")


class Transfer(_In):
    reason: str = Field(max_length=300)


_TOOLS: dict[str, tuple[str, type[_In]]] = {
    "search_catalog": (
        "Find products by Hinglish name, brand or quantity. Returns the top 5 with id, name, "
        "size and price in rupees. Call before adding anything.",
        SearchCatalog,
    ),
    "add_item": ("Add a product that is not yet in the cart.", AddItem),
    "update_item": (
        "Change the quantity of a cart line, or swap it to another size with new_product_id: "
        "'atta 5 kilo kar do, ek bag' is the 5 kg pack with qty 1, not 5 of the 1 kg pack.",
        UpdateItem,
    ),
    "remove_item": ("Remove a product from the cart.", RemoveItem),
    "get_cart": ("Current cart lines with ids, quantities and the total in rupees.", _In),
    "start_read_back": (
        "Call right before reading the whole order and total back to the caller.",
        _In,
    ),
    "accept_read_back": ("Call when the caller agrees to the order as read back.", _In),
    "set_fulfilment": (
        "Record delivery (with address) or pickup, and cash or UPI payment.",
        SetFulfilment,
    ),
    "confirm_order": (
        "Place the order. Only works after the read-back was accepted and fulfilment is set.",
        _In,
    ),
    "take_message": (
        "Leave a callback message about credit, complaints or a request for a person.",
        TakeMessage,
    ),
    "transfer_to_shopkeeper": (
        "Hand the call to the shopkeeper when you cannot help or the caller asks for a person.",
        Transfer,
    ),
}


def _rupees(paise: int) -> float | int:
    return paise // 100 if paise % 100 == 0 else paise / 100


HINT_MIN_SCORE = 0.4
_SEVERAL_ITEMS = re.compile(r"\b(?:aur|and)\b|[,&]|\bऔर\b", re.IGNORECASE)


class OrderTools:
    """ToolRunner for one call."""

    def __init__(self, session: OrderSession, shop: ShopClient) -> None:
        self.session = session
        self.shop = shop

    @property
    def definitions(self) -> list[dict[str, Any]]:
        return [
            {
                "name": name,
                "description": desc,
                "input_schema": model.model_json_schema(),
                "eager_input_streaming": True,  # inputs are validated in run()
            }
            for name, (desc, model) in _TOOLS.items()
        ]

    async def run(self, name: str, args: object) -> tuple[str, bool]:
        if name not in _TOOLS:
            return _err("unknown_tool", f"There is no tool called {name}."), True
        try:
            parsed = _TOOLS[name][1].model_validate(args)
        except ValidationError as e:
            return _err("invalid_input", e.errors(include_url=False)[0]["msg"]), True
        try:
            return json.dumps(await getattr(self, f"_{name}")(parsed), ensure_ascii=False), False
        except ToolError as e:
            return _err(e.code, e.hint), True
        except httpx.HTTPStatusError as e:
            if e.response.status_code >= 500:
                return _err("backend_unavailable", _DOWN), True
            detail = e.response.json().get("detail", "") if _is_json(e.response) else ""
            hint = f"The shop rejected this: {detail}. Tell the caller and fix the order."
            return _err("order_rejected", hint), True
        except httpx.HTTPError:
            return _err("backend_unavailable", _DOWN), True

    async def _search_catalog(self, a: SearchCatalog) -> dict[str, Any]:
        r = await self.shop.search(a.query)
        return {
            "quantity_heard": r["quantity"],
            "results": [
                {"id": h["id"], "name": h["name"], "size": h["size"],
                 "price_rupees": _rupees(h["price_paise"])}
                for h in r["results"]
            ],
        }  # fmt: skip

    async def _add_item(self, a: AddItem) -> dict[str, Any]:
        if not (product := await self.shop.product(a.product_id)):
            raise ToolError("unknown_product", "No such product in stock; search again.")
        self.session.add_item(product, a.qty)
        return self._cart()

    async def _update_item(self, a: UpdateItem) -> dict[str, Any]:
        swap = None
        if a.new_product_id is not None and not (swap := await self.shop.product(a.new_product_id)):
            raise ToolError("unknown_product", "No such product in stock; search again.")
        self.session.update_item(a.product_id, a.qty, swap)
        return self._cart()

    async def _remove_item(self, a: RemoveItem) -> dict[str, Any]:
        self.session.remove_item(a.product_id)
        return self._cart()

    async def _get_cart(self, _: _In) -> dict[str, Any]:
        return self._cart()

    async def _start_read_back(self, _: _In) -> dict[str, Any]:
        self.session.start_read_back()
        return self._cart()

    async def _accept_read_back(self, _: _In) -> dict[str, Any]:
        self.session.accept_read_back()
        return {"state": self.session.state}

    async def _set_fulfilment(self, a: SetFulfilment) -> dict[str, Any]:
        a.address = _clean_address(a.address)
        self.session.set_fulfilment(Fulfilment(a.mode, a.payment, a.address))
        return {"fulfilment": a.model_dump()}

    async def _confirm_order(self, _: _In) -> dict[str, Any]:
        order_id = await self.session.confirm(self.shop.place)
        return {"order_id": order_id, "total_rupees": _rupees(self.session.total_paise)}

    async def _take_message(self, a: TakeMessage) -> dict[str, Any]:
        await self.shop.leave_message(self._call_id(), self.session.phone, a.text, "caller")
        return {"ok": True}

    def _call_id(self) -> str:
        if self.session.call_id is None:
            raise ToolError(
                "missing_call_id", "The call has no reference; ask the shopkeeper for help."
            )
        return self.session.call_id

    async def agent_failure(self, text: str) -> None:
        await self.shop.leave_message(self._call_id(), self.session.phone, text, "agent_failure")

    async def _transfer_to_shopkeeper(self, a: Transfer) -> dict[str, Any]:
        self.session.transfer(a.reason)
        return {"state": self.session.state}

    async def catalog_hint(self, text: str) -> str:
        """Shop matches for the caller's words, put beside the state note so the model can
        add_item without a search round of its own: one Groq round trip (~0.3-0.6 s) less
        on ordering turns. Only while items are being taken; never fails the turn."""
        if self.session.state not in (CallState.GREETING, CallState.TAKING_ITEMS):
            return ""
        if _SEVERAL_ITEMS.search(text):
            # One search over "doodh aur Tata namak" is dominated by the milk: Tata Salt fell
            # out of the top 5 and the model took Tata Rock Salt from the hint. Item by item,
            # its own searches get both right.
            return ""
        try:
            found = await self.shop.search(text[:200]) if text.strip() else {"results": []}
            hits, quantity = found["results"], found.get("quantity")
        except (httpx.HTTPError, KeyError):
            return ""
        # Only a confident match: "Theek hai, ek pack de do" names no product, and its best
        # hit (rice, 0.23) once replaced the butter discussed a turn earlier. Real mentions
        # score 0.46+, filler lines 0.33 or less; below the bar the model searches itself.
        if not hits or hits[0].get("score", 0) < HINT_MIN_SCORE:
            return ""
        items = "; ".join(
            f"{h['id']} {h['name']} {h['size']} {_rupees(h['price_paise'])} rupaye" for h in hits
        )
        # Same facts the search_catalog result gives, including the quantity it heard:
        # seen live, "sau gram" with no quantity shown let the model add the 500 g pack.
        heard = ""
        if quantity:
            unit = f" {quantity['unit']}" if quantity["unit"] else ""
            heard = f" (heard {quantity['amount']:g}{unit})"
        return f"[catalog matches{heard}: {items}. add_item with an id that fits, else search]"

    def state_note(self) -> str:
        """One line put before each caller message so the model keeps the cart between turns
        (only spoken text stays in history; tool results don't)."""
        s = self.session
        lines = "; ".join(
            f"{pid} {ln.product.name} {ln.product.size} x{ln.qty}" for pid, ln in s.cart.items()
        )
        f = s.fulfilment
        fulfil = f"; fulfilment {f.mode} {f.payment}" if f else ""
        cart = f"cart {lines}; total {_rupees(s.total_paise)} rupaye" if lines else "cart empty"
        return f"[order: step {s.state}; {cart}{fulfil}]"

    def _cart(self) -> dict[str, Any]:
        lines = [
            {"product_id": pid, "name": ln.product.name, "size": ln.product.size, "qty": ln.qty,
             "line_rupees": _rupees(ln.total_paise)}
            for pid, ln in self.session.cart.items()
        ]  # fmt: skip
        return {
            "state": self.session.state,
            "lines": lines,
            "total_rupees": _rupees(self.session.total_paise),
        }


_DOWN = "The shop system is not responding. Apologise and offer to take a message."


# BL-28 TS-11: "Delivery House 12 Sector 14 par" was saved with "Delivery" in the address.
_ADDRESS_LEAD = re.compile(r"^(?:\s*(?:delivery|deliver|address|pata)\b[\s,:.-]*)+", re.I)
_ADDRESS_TAIL = re.compile(r"[\s,]+(?:par|pe)\s*[.!]*\s*$", re.I)


def _clean_address(address: str | None) -> str | None:
    """Drop the caller's framing words: the shopkeeper reads only the address."""
    if address is None:
        return None
    return _ADDRESS_TAIL.sub("", _ADDRESS_LEAD.sub("", address)).strip()


def _is_json(r: httpx.Response) -> bool:
    return str(r.headers.get("content-type", "")).startswith("application/json")


def _err(code: str, hint: str) -> str:
    return json.dumps({"error": code, "hint": hint})
