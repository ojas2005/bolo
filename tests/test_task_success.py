"""Offline eval tests: synthetic providers and in-memory shop, never live credentials."""

import json
from collections.abc import AsyncGenerator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import httpx
import pytest
from groq import RateLimitError

from bolo.dialogue.order import CallState, Fulfilment, OrderDraft, OrderSession, Product
from bolo.dialogue.prompt import greeting, system_prompt
from bolo.llm import ChatTurn
from bolo.llm.base import ToolRunner
from eval.common import SHOP, CallResult, RecordedTools, run_call
from eval.task_success import (
    SCRIPTS,
    ExpectedOrder,
    Script,
    daily_cap,
    pending_scripts,
    read_results,
    run_scripts,
    score,
    summarize,
)

MILK = Product(1, "Amul Taaza Milk", "500 ml", 2700)
BUTTER = Product(2, "Amul Butter", "100 g", 5800)


def test_scripts_well_formed() -> None:
    catalog = json.loads(
        (Path(__file__).resolve().parents[1] / "src/bolo/shop/catalog.json").read_text()
    )
    products = {(p["name"], p["size"]) for p in catalog}
    assert len(SCRIPTS) == len({s.id for s in SCRIPTS}) == 30
    assert {s.id for s in SCRIPTS} == {f"TS-{n:02}" for n in range(1, 31)}
    for script in SCRIPTS:
        assert script.lines and all(isinstance(line, str) and line.strip() for line in script.lines)
        if isinstance(script.expected, ExpectedOrder):
            assert script.expected.items
            for product, qty in script.expected.items.items():
                assert product in products
                assert type(qty) is int and qty > 0
            f = script.expected.fulfilment
            assert f.mode in {"pickup", "delivery"} and f.payment in {"cash", "upi"}
            assert f.mode != "delivery" or f.address
            assert f.payment in script.lines[0]
            assert (f.address or "pickup") in script.lines[0]
            assert script.lines[-1] == "Haan, sahi hai."
        else:
            assert script.expected in {"message", "handoff"}


def confirmed_result() -> CallResult:
    session = OrderSession("+919876543210")
    session.add_item(MILK, 2)
    session.fulfilment = Fulfilment("pickup", "cash")
    session.state = CallState.CONFIRMED
    session.order_id = 42
    return CallResult(session)


def test_score_exact_confirmed_order() -> None:
    assert score(SCRIPTS[0], confirmed_result()) == (True, "exact confirmed order")


@pytest.mark.parametrize(
    "change", ["qty", "extra", "missing", "size", "payment", "mode", "state", "id"]
)
def test_score_rejects_wrong_order(change: str) -> None:
    result = confirmed_result()
    s = result.session
    if change == "qty":
        s.cart[MILK.id].qty = 1
    elif change == "extra":
        s.cart[BUTTER.id] = replace(s.cart[MILK.id], product=BUTTER)
    elif change == "missing":
        s.cart.clear()
    elif change == "size":
        s.cart[MILK.id].product = replace(MILK, size="1 l")
    elif change == "payment":
        s.fulfilment = Fulfilment("pickup", "upi")
    elif change == "mode":
        s.fulfilment = Fulfilment("delivery", "cash", "B-204 Green Park")
    elif change == "state":
        s.state = CallState.READ_BACK
    else:
        s.order_id = None
    ok, reason = score(SCRIPTS[0], result)
    assert not ok and reason


def test_delivery_address_is_part_of_exact_fulfilment() -> None:
    result = confirmed_result()
    expected = ExpectedOrder(
        {(MILK.name, MILK.size): 2}, Fulfilment("delivery", "cash", "House 12")
    )
    script = Script("delivery", ["x"], expected)
    result.session.fulfilment = expected.fulfilment
    assert score(script, result)[0]
    result.session.fulfilment = Fulfilment("delivery", "cash", "Wrong address")
    assert not score(script, result)[0]
    result.session.fulfilment = Fulfilment("delivery", "cash", "house 12.")  # same, written
    assert score(script, result)[0]  # differently: case and punctuation don't count


def test_message_needs_successful_tool_and_handoff_needs_state() -> None:
    message, handoff = SCRIPTS[-2:]
    result = CallResult()
    result.transcript.append({"role": "assistant", "content": "Message le liya."})
    assert not score(message, result)[0]
    result.tool_calls.append({"name": "take_message", "is_error": True})
    assert not score(message, result)[0]
    result.tool_calls.append({"name": "take_message", "is_error": False})
    assert score(message, result)[0]
    assert not score(handoff, result)[0]
    result.session.transfer("caller wants a person")
    assert score(handoff, result)[0]
    assert not score(message, CallResult(result.session))[0]


class Shop:
    def __init__(self) -> None:
        self.messages: list[str] = []
        self.orders: list[OrderDraft] = []

    async def search(self, query: str) -> dict[str, Any]:
        return {"quantity": None, "results": []}

    async def product(self, product_id: int) -> Product | None:
        return MILK if product_id == MILK.id else None

    async def place(self, draft: OrderDraft) -> int:
        self.orders.append(draft)
        return 42

    async def leave_message(
        self, call_id: str, phone: str, text: str, reason: Literal["caller", "agent_failure"]
    ) -> None:
        assert call_id.startswith("eval-")
        self.messages.append(text)


class Provider:
    def __init__(
        self, turns: list[list[tuple[str, object]] | Exception], replies: list[str] | None = None
    ) -> None:
        self.turns = iter(turns)
        self.replies = iter(replies or [])
        self.histories: list[list[ChatTurn]] = []

    async def warm(self) -> None:
        raise AssertionError("evals should not warm or contact a provider")

    async def stream(
        self, system: str, history: Sequence[ChatTurn], tools: ToolRunner | None = None
    ) -> AsyncGenerator[str]:
        assert system == system_prompt(SHOP)
        assert tools is not None
        self.histories.append(list(history))
        turn = next(self.turns)
        if isinstance(turn, Exception):
            raise turn
        for name, args in turn:
            _, error = await tools.run(name, args)
            assert not error
        yield next(self.replies, "Theek hai.")


async def test_shared_call_loop_records_real_tools_and_state() -> None:
    provider = Provider(
        [
            [("add_item", {"product_id": 1, "qty": 2}), ("start_read_back", {})],
            [
                ("accept_read_back", {}),
                ("set_fulfilment", {"mode": "pickup", "payment": "cash"}),
                ("confirm_order", {}),
            ],
        ]
    )
    shop = Shop()
    result = await run_call(provider, shop, SCRIPTS[0].lines + ["must not run"])
    assert score(SCRIPTS[0], result)[0]
    assert len(shop.orders) == 1
    assert provider.histories[0][1]["content"] == greeting(SHOP)
    assert "step greeting; cart empty" in provider.histories[0][-1]["content"]
    assert (
        "step read_back; cart 1 Amul Taaza Milk 500 ml x2" in provider.histories[1][-1]["content"]
    )
    assert [t["content"] for t in result.transcript if t["role"] == "user"][1:] == SCRIPTS[0].lines
    assert result.tool_calls[-1]["name"] == "confirm_order"
    assert result.tokens is None


async def test_message_tool_records_backend_success_and_failure() -> None:
    shop = Shop()
    result = await run_call(
        Provider([[("take_message", {"text": "Credit callback"})]]), shop, ["x"]
    )
    assert result.message_taken and shop.messages == ["Credit callback"]
    failed = CallResult(OrderSession("phone"))  # missing call reference must not count
    _, error = await RecordedTools(failed, shop).run("take_message", {"text": "x"})
    assert error and not failed.message_taken


def test_resume_and_only_select_recorded_ids(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"
    assert pending_scripts(None, True, path) == SCRIPTS
    path.write_text(json.dumps({"id": "TS-01", "passed": False}) + "\n")
    assert pending_scripts("TS-01, TS-02", True, path) == [SCRIPTS[1]]
    assert pending_scripts("TS-01,TS-02", False, path) == SCRIPTS[:2]
    assert len(pending_scripts(None, True, path)) == 29
    with pytest.raises(ValueError, match="Unknown script ids"):
        pending_scripts("TS-99", False, path)


def rate_limit(message: str) -> RateLimitError:
    return RateLimitError(
        message,
        response=httpx.Response(429, request=httpx.Request("POST", "https://offline.invalid")),
        body={"error": {"message": message}},
    )


async def test_daily_cap_keeps_results_and_resume_retries_interrupted_call(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "results" / "task_success.jsonl"
    first, second = SCRIPTS[-2:]
    provider = Provider(
        [
            [("take_message", {"text": "Complaint callback"})],
            rate_limit("Rate limit reached on tokens per day (TPD)"),
        ]
    )
    assert await run_scripts(provider, Shop(), [first, second], path, "TS-29,TS-30")
    before = path.read_text()
    record = read_results(path)[first.id]
    assert record["passed"] and record["transcript"] and record["tool_calls"]
    assert record["final_cart"] == [] and record["state"] == "greeting"
    assert "tokens" in record and second.id not in read_results(path)
    assert "--resume --only TS-29,TS-30" in capsys.readouterr().out
    pending = pending_scripts("TS-29,TS-30", True, path)
    assert pending == [second]
    resumed = Provider([[("transfer_to_shopkeeper", {"reason": "person requested"})]])
    assert not await run_scripts(resumed, Shop(), pending, path)
    assert path.read_text().startswith(before)
    assert len(read_results(path)) == 2 and summarize(path) == 0


async def test_minute_limit_is_not_misreported_as_daily_cap(tmp_path: Path) -> None:
    error = rate_limit("tokens per minute (TPM)")
    assert not daily_cap(error)
    with pytest.raises(RateLimitError):
        await run_scripts(Provider([error]), Shop(), [SCRIPTS[0]], tmp_path / "r.jsonl")


@pytest.mark.parametrize(("passed", "status"), [(26, 1), (27, 0), (30, 0)])
def test_acceptance_threshold_and_latest_attempt(
    tmp_path: Path, passed: int, status: int, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "r.jsonl"
    assert summarize(path) == 1
    records = [
        {"id": s.id, "passed": i < passed, "reason": "wrong qty"} for i, s in enumerate(SCRIPTS)
    ]
    # An old attempt must not count twice in the denominator.
    path.write_text("\n".join(json.dumps(r) for r in [records[-1], *records]) + "\n")
    assert summarize(path) == status
    output = capsys.readouterr().out
    assert f"{passed}/30" in output
    if passed < 30:
        assert "FAIL TS-30: wrong qty" in output


async def test_caller_agrees_again_when_the_agent_reconfirms_but_only_twice() -> None:
    read_back = [("add_item", {"product_id": 1, "qty": 2}), ("start_read_back", {})]
    confirm = [("accept_read_back", {}), ("set_fulfilment", {"mode": "pickup", "payment": "cash"}),
               ("confirm_order", {})]  # fmt: skip
    # The agent asks again after the caller's "haan" (seen live in TS-04), then confirms.
    provider = Provider([read_back, [], confirm], replies=["Sahi hai?", "Theek hai?", "Done."])
    result = await run_call(provider, Shop(), ["2 doodh, pickup, cash", "Haan, sahi hai."])
    assert score(SCRIPTS[0], result)[0] and result.extra_turns == 1

    # An agent that never stops re-asking still fails, after two agreeing replies.
    stuck = Provider([read_back, [], [], []], replies=["Sahi hai?"] * 4)
    result = await run_call(stuck, Shop(), ["2 doodh, pickup, cash", "Haan, sahi hai."])
    assert not score(SCRIPTS[0], result)[0] and result.extra_turns == 2
