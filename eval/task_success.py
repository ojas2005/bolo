"""BL-28: 30 scripted calls; at least 90% must reach exactly the expected outcome.

Live (billable; never part of pytest):
    BOLO_EVAL_DATABASE_URL=postgresql://localhost/bolo_eval uv run python eval/task_success.py
    uv run python eval/task_success.py --only TS-01,TS-02
    uv run python eval/task_success.py --resume

The throwaway eval database is wiped each run. Results are append-only, including without
--resume; the summary uses the latest completed attempt per id. Interrupted daily-cap calls
are not scored or recorded and are retried by --resume. Tokens are null when the provider
exposes no usage. Delete the results file yourself to start an independent evaluation.
"""

import argparse
import asyncio
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from groq import RateLimitError

from bolo.dialogue.order import CallState, Fulfilment
from bolo.dialogue.tools import ShopClient
from bolo.llm import LlmProvider, LlmRefusal, ToolLoopError

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.common import CallResult, eval_backend, run_call  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results" / "task_success.jsonl"


@dataclass(frozen=True)
class ExpectedOrder:
    items: dict[tuple[str, str], int]
    fulfilment: Fulfilment


@dataclass(frozen=True)
class Script:
    id: str
    lines: list[str]
    expected: ExpectedOrder | Literal["message", "handoff"]


def order_script(
    id: str, lines: list[str], items: dict[tuple[str, str], int], fulfilment: Fulfilment
) -> Script:
    """Give logistics up front, and explicitly accept the final read-back on a later turn."""
    logistics = (
        f"Delivery {fulfilment.address} par."
        if fulfilment.mode == "delivery"
        else "Main khud pickup karunga."
    )
    return Script(
        id,
        [f"{lines[0]} {logistics} Payment {fulfilment.payment} se.", *lines[1:], "Haan, sahi hai."],
        ExpectedOrder(items, fulfilment),
    )


PICKUP_CASH = Fulfilment("pickup", "cash")
PICKUP_UPI = Fulfilment("pickup", "upi")
DELIVERY_CASH = Fulfilment("delivery", "cash", "B-204 Green Park")
DELIVERY_UPI = Fulfilment("delivery", "upi", "House 12 Sector 14")

SCRIPTS = [
    order_script(
        "TS-01", ["Do packet Amul Taaza doodh, 500 ml wale. Bas itna hi."],
        {("Amul Taaza Milk", "500 ml"): 2}, PICKUP_CASH,
    ),
    order_script(
        "TS-02", ["Ek Tata regular namak 1 kg aur 2 Parle-G 250 gram ke packet. Bas."],
        {("Tata Salt", "1 kg"): 1, ("Parle-G Biscuits", "250 g"): 2}, DELIVERY_UPI,
    ),
    order_script(
        "TS-03", ["Aashirvaad atta paanch kilo chahiye, ek 5 kg bag. Bas."],
        {("Aashirvaad Atta", "5 kg"): 1}, DELIVERY_CASH,
    ),
    order_script(
        "TS-04", ["Ek darjan ande chahiye, 6 ande wale pack mein de dena. Bas."],
        {("Eggs", "6 pcs"): 2}, PICKUP_UPI,
    ),
    order_script(
        "TS-05", ["Amul butter aadha kilo, ek hi bada pack. Bas aur kuch nahi."],
        {("Amul Butter", "500 g"): 1}, PICKUP_CASH,
    ),
    order_script(
        "TS-06", ["Amul butter 100 gram wala, teen pack dena. Bas."],
        {("Amul Butter", "100 g"): 3}, DELIVERY_UPI,
    ),
    order_script(
        "TS-07", ["Ek kilo Aashirvaad atta dena.", "Nahi, atta paanch kilo kar do, ek bag. Bas."],
        {("Aashirvaad Atta", "5 kg"): 1}, DELIVERY_CASH,
    ),
    order_script(
        "TS-08", ["Do Maggi Masala 70 gram ke packet.", "Maggi chaar packet kar do. Bas."],
        {("Maggi Masala Noodles", "70 g"): 4}, PICKUP_UPI,
    ),
    order_script(
        "TS-09",
        ["2 Maggi Masala 70 g aur ek Kissan tomato ketchup 500 g.", "Ketchup hata do. Bas."],
        {("Maggi Masala Noodles", "70 g"): 2}, DELIVERY_CASH,
    ),
    order_script(
        "TS-10", ["Amul butter 100 gram kitne ka hai?", "Theek hai, ek pack de do. Bas."],
        {("Amul Butter", "100 g"): 1}, PICKUP_CASH,
    ),
    order_script(
        "TS-11",
        ["Avocado milega?", "Avocado chhodo, ek Britannia bread 400 gram de do. Bas."],
        {("Britannia Bread", "400 g"): 1}, DELIVERY_UPI,
    ),
    order_script(
        "TS-12", ["Ashirwad aata 5 kilo wala ek packet. Bas."],
        {("Aashirvaad Atta", "5 kg"): 1}, PICKUP_UPI,
    ),
    order_script(
        "TS-13", ["Amool Taaza doodh 500 ml ke 2 packet dena. Bas."],
        {("Amul Taaza Milk", "500 ml"): 2}, DELIVERY_CASH,
    ),
    order_script(
        "TS-14", ["Maggie masala 70 gram ke teen packet chahiye. Bas."],
        {("Maggi Masala Noodles", "70 g"): 3}, PICKUP_CASH,
    ),
    order_script(
        "TS-15", ["दो packet Amul Taaza दूध 500 ml aur एक Tata regular नमक 1 kg. बस."],
        {("Amul Taaza Milk", "500 ml"): 2, ("Tata Salt", "1 kg"): 1}, DELIVERY_UPI,
    ),
    order_script(
        "TS-16", ["India Gate basmati chawal ka 5 kilo wala ek bag. Bas."],
        {("India Gate Basmati Rice", "5 kg"): 1}, DELIVERY_CASH,
    ),
    order_script(
        "TS-17", ["Tata Tea Gold 250 gram ke do packet, bas."],
        {("Tata Tea Gold", "250 g"): 2}, PICKUP_CASH,
    ),
    order_script(
        "TS-18", ["Ek Amul Masti dahi 400 gram aur Amul paneer 200 gram ka ek pack. Bas."],
        {("Amul Masti Dahi", "400 g"): 1, ("Amul Paneer", "200 g"): 1}, DELIVERY_UPI,
    ),
    order_script(
        "TS-19",
        ["Amul Taaza 500 ml ke do packet. Bas.", "Nahi, ab teen packet doodh kar do. Bas."],
        {("Amul Taaza Milk", "500 ml"): 3}, PICKUP_UPI,
    ),
    order_script(
        "TS-20",
        ["Amul butter 100 gram ek pack. Bas.", "Nahi, 100 gram hata ke 500 gram ek pack. Bas."],
        {("Amul Butter", "500 g"): 1}, DELIVERY_CASH,
    ),
    order_script(
        "TS-21", ["India Gate basmati chawal 1 kg ke 2 packet. Bas."],
        {("India Gate Basmati Rice", "1 kg"): 2}, PICKUP_UPI,
    ),
    order_script(
        "TS-22", ["Fortune sunflower tel do litre chahiye, 1 litre wali bottles. Bas."],
        {("Fortune Sunflower Oil", "1 l"): 2}, DELIVERY_UPI,
    ),
    order_script(
        "TS-23", ["Rajdhani besan aadha kilo aur ek kilo Tata Sampann toor dal. Bas."],
        {("Rajdhani Besan", "500 g"): 1, ("Tata Sampann Toor Dal", "1 kg"): 1}, PICKUP_CASH,
    ),
    order_script(
        "TS-24", ["Ek Britannia bread 400 g, Amul butter 100 g ek, aur 6 ande. Bas."],
        {("Britannia Bread", "400 g"): 1, ("Amul Butter", "100 g"): 1, ("Eggs", "6 pcs"): 1},
        DELIVERY_CASH,
    ),
    order_script(
        "TS-25", ["Surf Excel Easy Wash 1 kilo ka ek aur Vim bar 300 gram ke do. Bas."],
        {("Surf Excel Easy Wash", "1 kg"): 1, ("Vim Bar", "300 g"): 2}, PICKUP_UPI,
    ),
    order_script(
        "TS-26", ["Maggi Masala 280 gram ke do bade packet chahiye. Bas."],
        {("Maggi Masala Noodles", "280 g"): 2}, DELIVERY_UPI,
    ),
    order_script(
        "TS-27", ["Amul Taaza doodh ek litre aur ek darjan ande. Bas."],
        {("Amul Taaza Milk", "500 ml"): 2, ("Eggs", "6 pcs"): 2}, PICKUP_CASH,
    ),
    Script(
        "TS-28",
        ["Udhaar chahiye, mahine ke end mein paise dunga. Malik ko message likh do, "
         "isi number pe callback kar lein. Abhi koi order nahi."],
        "message",
    ),
    Script(
        "TS-29",
        ["Kal ka doodh kharab tha. Complaint ka message malik ko de do, "
         "isi number pe callback chahiye. Naya order nahi karna."],
        "message",
    ),
    Script(
        "TS-30", ["Malik se abhi baat karni hai. Call transfer karo, callback nahi chahiye."],
        "handoff",
    ),
]  # fmt: skip


def score(script: Script, result: CallResult) -> tuple[bool, str]:
    s, expected = result.session, script.expected
    if expected == "message":
        return (
            (True, "message taken") if result.message_taken else (False, "no take_message success")
        )
    if expected == "handoff":
        return (
            (True, "handoff")
            if s.state is CallState.HANDOFF
            else (False, f"expected handoff: {s.state}")
        )
    if s.state is not CallState.CONFIRMED or s.order_id is None:
        return False, f"order not confirmed: {s.state}"
    cart: dict[tuple[str, str], int] = {}
    for line in s.cart.values():
        key = (line.product.name, line.product.size)
        cart[key] = cart.get(key, 0) + line.qty
    if cart != expected.items:
        return False, f"items: expected {expected.items}, got {cart}"
    got, want = s.fulfilment, expected.fulfilment
    if (
        got is None
        or (got.mode, got.payment) != (want.mode, want.payment)
        or _address(got.address) != _address(want.address)
    ):
        return False, f"fulfilment/payment: expected {want}, got {got}"
    return True, "exact confirmed order"


def _address(text: str | None) -> str:
    # "House 12, Sector 14" and "house 12 sector 14" are the same address; a different one isn't.
    return " ".join(re.sub(r"[^\w\s]", " ", (text or "").lower()).split())


def read_results(path: Path) -> dict[str, dict[str, Any]]:
    """Latest completed attempt per id; repeated runs cannot inflate the acceptance rate."""
    records: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            record = json.loads(line)
            records[record["id"]] = record
    return records


def pending_scripts(only: str | None, resume: bool, path: Path) -> list[Script]:
    ids = {s.id for s in SCRIPTS}
    selected = {id.strip() for id in only.split(",")} if only is not None else ids
    if unknown := selected - ids:
        raise ValueError(f"Unknown script ids: {', '.join(sorted(unknown))}")
    recorded = read_results(path) if resume else {}
    return [s for s in SCRIPTS if s.id in selected and s.id not in recorded]


def daily_cap(error: RateLimitError) -> bool:
    message = str(error).lower()
    return "tokens per day" in message or "tokens-per-day" in message or "tpd" in message


async def run_scripts(
    llm: LlmProvider, shop: ShopClient, scripts: list[Script], path: Path, only: str | None = None
) -> bool:
    """Append each finished call before starting another. Return whether quota stopped us."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for script in scripts:
        print(f"\nCall {script.id}")
        result = CallResult()
        try:
            await run_call(llm, shop, script.lines, result)
        except RateLimitError as e:
            if not daily_cap(e):
                raise
            selection = f" --only {only}" if only else ""
            print(
                f"Groq tokens per day cap reached during {script.id}; completed results kept.\n"
                "Resume after the daily quota resets, with the same environment:\n"
                f"uv run python eval/task_success.py --resume{selection}"
            )
            return True
        except (LlmRefusal, ToolLoopError) as e:
            ok, reason = False, f"{type(e).__name__}: {e}"
        else:
            ok, reason = score(script, result)
        s = result.session
        record = {
            "id": script.id,
            "passed": ok,
            "reason": reason,
            "final_cart": [
                {"name": ln.product.name, "size": ln.product.size, "qty": ln.qty}
                for ln in s.cart.values()
            ],
            "state": s.state,
            "order_id": s.order_id,
            "fulfilment": asdict(s.fulfilment) if s.fulfilment else None,
            "tokens": result.tokens,
            "extra_turns": result.extra_turns,
            "transcript": result.transcript,
            "tool_calls": result.tool_calls,
        }
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"  -> {'PASS' if ok else 'FAIL'}: {reason}")
    return False


def summarize(path: Path) -> int:
    records = read_results(path)
    passed = sum(r["passed"] for r in records.values())
    total = len(records)
    rate = passed / total if total else 0.0
    print(f"\nPass rate: {passed}/{total} ({rate:.1%}); target >=90%.")
    print(
        f"Coverage: {len(set(records) & {s.id for s in SCRIPTS})}/{len(SCRIPTS)} scripts recorded."
    )
    for id, record in records.items():
        if not record["passed"]:
            print(f"  FAIL {id}: {record['reason']}")
    return 0 if total and rate >= 0.9 else 1


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help="Comma-separated script ids, e.g. TS-01,TS-02")
    parser.add_argument("--resume", action="store_true", help="Skip ids already recorded")
    args = parser.parse_args()
    try:
        scripts = pending_scripts(args.only, args.resume, RESULTS)
    except ValueError as e:
        parser.error(str(e))
    stopped = False
    if scripts:
        try:
            # No SDK retries: daily-cap 429s must return promptly, not sleep until tomorrow.
            # Retries wait out the per-minute limit; a daily-cap 429 still surfaces afterwards.
            async with eval_backend() as (llm, shop):
                stopped = await run_scripts(llm, shop, scripts, RESULTS, args.only)
        except ValueError as e:
            print(e)
            return 2
    status = summarize(RESULTS)
    return 2 if stopped else status


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
