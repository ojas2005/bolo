"""Order state machine. It, not the LLM, owns the ordering rules.

Every rule break raises ToolError; the tool layer returns its code and hint to the LLM as the
tool result, and the LLM recovers in speech (e.g. reads the order back before confirming).
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

MAX_QTY = 100


class CallState(StrEnum):
    GREETING = "greeting"
    TAKING_ITEMS = "taking_items"
    READ_BACK = "read_back"
    FULFILMENT = "fulfilment"  # read-back accepted; capturing delivery and payment
    CONFIRMED = "confirmed"
    GOODBYE = "goodbye"
    HANDOFF = "handoff"


class ToolError(Exception):
    def __init__(self, code: str, hint: str) -> None:
        super().__init__(f"{code}: {hint}")
        self.code = code
        self.hint = hint  # instruction for the LLM, not shown to the caller verbatim


@dataclass(frozen=True)
class Product:
    id: int
    name: str
    size: str
    price_paise: int


@dataclass
class CartLine:
    product: Product
    qty: int

    @property
    def total_paise(self) -> int:
        return self.product.price_paise * self.qty


@dataclass(frozen=True)
class Fulfilment:
    mode: Literal["delivery", "pickup"]
    payment: Literal["cash", "upi"]
    address: str | None = None


@dataclass(frozen=True)
class OrderDraft:
    phone: str
    lines: tuple[tuple[int, int], ...]  # (product_id, qty)
    fulfilment: Fulfilment
    total_paise: int
    ref: str | None = None


_EDITABLE = {CallState.GREETING, CallState.TAKING_ITEMS, CallState.READ_BACK, CallState.FULFILMENT}
_FINAL = {CallState.CONFIRMED, CallState.GOODBYE, CallState.HANDOFF}


@dataclass
class OrderSession:
    phone: str
    call_id: str | None = None
    state: CallState = CallState.GREETING
    cart: dict[int, CartLine] = field(default_factory=dict)
    fulfilment: Fulfilment | None = None
    order_id: int | None = None
    handoff_reason: str | None = None
    _confirming: bool = field(default=False, repr=False)
    _caller_turns: int = field(default=0, repr=False)
    _read_back_turn: int = field(default=-1, repr=False)

    def caller_turn(self) -> None:
        """The pipeline calls this each time the caller finishes speaking."""
        self._caller_turns += 1

    @property
    def total_paise(self) -> int:
        return sum(line.total_paise for line in self.cart.values())

    # --- cart -------------------------------------------------------------------------------

    def add_item(self, product: Product, qty: int) -> None:
        self._editing()
        if product.id in self.cart:
            raise ToolError("already_in_cart", "Item is already in the cart; use update_item.")
        self.cart[product.id] = CartLine(product, _valid_qty(qty))
        self._cart_changed()

    def update_item(self, product_id: int, qty: int, swap: Product | None = None) -> None:
        """Change a line's quantity, or swap it to another size ("atta 5 kilo kar do, ek bag")."""
        self._editing()
        line, qty = self._line(product_id), _valid_qty(qty)
        if swap and swap.id != product_id:
            if swap.id in self.cart:
                raise ToolError("already_in_cart", "That size is already in the cart; update it "
                                "and remove this line.")  # fmt: skip
            # Rebuild in order so the read-back keeps the caller's sequence.
            self.cart = {
                (swap.id if pid == product_id else pid): ln for pid, ln in self.cart.items()
            }
            line.product = swap
        line.qty = qty
        self._cart_changed()

    def remove_item(self, product_id: int) -> None:
        self._editing()
        self._line(product_id)
        del self.cart[product_id]
        self._cart_changed()

    # --- read-back, fulfilment, confirm --------------------------------------------------------

    def start_read_back(self) -> list[CartLine]:
        """The agent is about to read the whole order and total back to the caller."""
        self._editing()
        if not self.cart:
            raise ToolError("empty_cart", "The cart is empty; ask what the caller wants.")
        self.state = CallState.READ_BACK
        self._read_back_turn = self._caller_turns
        return list(self.cart.values())

    def accept_read_back(self) -> None:
        """The caller agreed to the order exactly as it was read back."""
        if self.state is not CallState.READ_BACK:
            raise ToolError(
                "no_read_back", "Read the full order and total back with start_read_back first."
            )
        if self._caller_turns <= self._read_back_turn:
            # Seen live: the model read the order back and "agreed" for the caller in one reply.
            raise ToolError(
                "await_caller", "Stop and wait for the caller to confirm the read-back."
            )
        self.state = CallState.FULFILMENT

    def set_fulfilment(self, fulfilment: Fulfilment) -> None:
        self._editing()
        if fulfilment.mode == "delivery" and not (fulfilment.address or "").strip():
            raise ToolError("address_required", "Ask for the delivery address.")
        self.fulfilment = fulfilment

    async def confirm(self, place: Callable[[OrderDraft], Awaitable[int]]) -> int:
        """Create the order through `place` (the shop backend); state moves only on success."""
        if self.state in _FINAL:
            raise ToolError("call_closed", f"The call is already {self.state}.")
        if self._confirming:
            raise ToolError("confirm_in_progress", "The order is being placed; wait for it.")
        if not self.cart:
            raise ToolError("empty_cart", "The cart is empty; there is nothing to confirm.")
        if self.state is not CallState.FULFILMENT:
            if self.state is CallState.READ_BACK and self._caller_turns > self._read_back_turn:
                # Seen live: the caller said "haan" but the model never recorded it.
                raise ToolError(
                    "read_back_not_accepted",
                    "The caller replied to the read-back. If they agreed, call "
                    "accept_read_back and then confirm_order; don't read it back again.",
                )
            raise ToolError(
                "read_back_required",
                "Read the full order and total back and get the caller's agreement first.",
            )
        if self.fulfilment is None:
            raise ToolError("fulfilment_required", "Ask delivery or pickup, and cash or UPI.")
        draft = OrderDraft(
            phone=self.phone,
            ref=self.call_id,
            lines=tuple((pid, line.qty) for pid, line in self.cart.items()),
            fulfilment=self.fulfilment,
            total_paise=self.total_paise,
        )
        # Parallel tool calls could run during the await: lock out edits and a second confirm.
        self._confirming = True
        try:
            self.order_id = await place(draft)
        finally:
            self._confirming = False
        self.state = CallState.CONFIRMED
        return self.order_id

    # --- endings ------------------------------------------------------------------------------

    def transfer(self, reason: str) -> None:
        if self.state in _FINAL:
            raise ToolError("call_closed", f"The call is already {self.state}.")
        self.handoff_reason = reason
        self.state = CallState.HANDOFF

    def end_call(self) -> None:
        self.state = CallState.GOODBYE

    # --- helpers ------------------------------------------------------------------------------

    def _editing(self) -> None:
        if self._confirming:
            raise ToolError("confirm_in_progress", "The order is being placed; it can't change.")
        if self.state not in _EDITABLE:
            raise ToolError("call_closed", f"The order can't change: the call is {self.state}.")

    def _line(self, product_id: int) -> CartLine:
        if product_id not in self.cart:
            raise ToolError("not_in_cart", "That item is not in the cart; check get_cart.")
        return self.cart[product_id]

    def _cart_changed(self) -> None:
        # Any change, including a correction during read-back, voids the read-back.
        self.state = CallState.TAKING_ITEMS


def _valid_qty(qty: int) -> int:
    if not 1 <= qty <= MAX_QTY:
        raise ToolError("bad_qty", f"Quantity must be 1 to {MAX_QTY}; use remove_item for zero.")
    return qty
