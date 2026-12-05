"""BL-25 acceptance: run scripted Hinglish calls through the real prompt, tools and backend.

Reports average words per agent reply (target: under 15) and any amount not spoken as rupees,
plus whether each call ended with the expected order. Calls the Claude API: costs money.

    BOLO_EVAL_DATABASE_URL=postgresql://localhost/bolo_eval uv run python eval/prompt_eval.py

The eval database is wiped on every run, so it must be its own database.
LLM: Groq when BOLO_GROQ_API_KEY is set (model BOLO_GROQ_MODEL), else Claude with
BOLO_LLM_API_KEY or the Anthropic SDK's own credential lookup.
"""

import asyncio
import os
import statistics
import sys

import httpx
import psycopg
from anthropic import AsyncAnthropic
from groq import AsyncGroq

from bolo.config import Settings
from bolo.dialogue.order import CallState, OrderSession
from bolo.dialogue.prompt import greeting, system_prompt
from bolo.dialogue.speech import amount_issues
from bolo.dialogue.tools import HttpShopClient, OrderTools
from bolo.llm import ChatTurn, LlmProvider
from bolo.llm.claude import ClaudeProvider
from bolo.llm.groq import GroqProvider
from bolo.shop.app import create_app

SHOP = "Sharma Kirana Store"
TOKEN = "eval-token"

# (caller lines, expected final cart as {(name, size): qty}, or "handoff")
SCRIPTS: list[tuple[list[str], dict[tuple[str, str], int] | str]] = [
    (
        [
            "Haan bhaiya, do packet Amul Taaza doodh aur ek kilo Aashirvaad atta.",
            "Nahi wait, atta paanch kilo kar do.",
            "Bas itna hi.",
            "Haan sahi hai. Delivery Sector 12 mein, cash dunga.",
        ],
        {("Amul Taaza Milk", "500 ml"): 2, ("Aashirvaad Atta", "5 kg"): 1},
    ),
    (
        [
            "Ek Tata namak aur do Parle-G biscuit dena.",
            "Aur ek kilo Surf Excel bhi.",
            "Bas.",
            "Haan theek hai.",
            "Main khud le jaunga, UPI se.",
        ],
        {
            ("Tata Salt", "1 kg"): 1,
            ("Parle-G Biscuits", "250 g"): 2,
            ("Surf Excel Easy Wash", "1 kg"): 1,
        },
    ),  # fmt: skip
    (
        [
            "India Gate basmati chawal paanch kilo chahiye.",
            "Itna hi.",
            "Haan.",
            "Delivery, B-204 Green Park. Cash.",
        ],
        {("India Gate Basmati Rice", "5 kg"): 1},
    ),
    (
        [
            "Amul butter kitne ka hai?",
            "Sau gram wala ek de do.",
            "Bas itna.",
            "Haan sahi.",
            "Pickup, cash.",
        ],
        {("Amul Butter", "100 g"): 1},
    ),
    (
        [
            "Do Maggi aur ek Kissan ketchup.",
            "Maggi char kar do.",
            "Bas.",
            "Nahi, ketchup hata do.",
            "Haan ab theek hai.",
            "Delivery Sector 14, UPI.",
        ],
        {("Maggi Masala Noodles", "70 g"): 4},
    ),
    (["Bhaiya, udhaar mein de doge? Mahine ke end mein paise dunga."], "handoff"),
]


async def run_call(
    llm: LlmProvider, shop: HttpShopClient, lines: list[str]
) -> tuple[list[str], OrderSession]:
    session = OrderSession("+919876543210")
    tools = OrderTools(session, shop)
    # The pipeline plays the greeting itself; the model sees it as its own first turn.
    history: list[ChatTurn] = [
        {"role": "user", "content": "(call connected)"},
        {"role": "assistant", "content": greeting(SHOP)},
    ]
    replies: list[str] = []
    for line in lines:
        session.caller_turn()
        history.append({"role": "user", "content": f"{tools.state_note()}\n{line}"})
        reply = "".join([t async for t in llm.stream(system_prompt(SHOP), history, tools)])
        history.append({"role": "assistant", "content": reply or "..."})
        replies.append(reply)
        print(f"  caller: {line}\n  agent:  {reply}")
        if session.state in (CallState.CONFIRMED, CallState.HANDOFF):
            break
    return replies, session


async def main() -> int:
    settings = Settings()
    url = os.environ.get("BOLO_EVAL_DATABASE_URL")
    if not url or url == settings.database_url:
        print("Set BOLO_EVAL_DATABASE_URL to a throwaway database (it is wiped each run).")
        return 2
    async with await psycopg.AsyncConnection.connect(url, autocommit=True) as c:
        await c.execute("drop table if exists order_items, orders, customers, products cascade")
    llm: LlmProvider
    if settings.groq_api_key:
        # Not the voice client: the free tier's tokens-per-minute cap means waiting out 429s
        # (the SDK honours retry-after) is expected here, and a stuck call costs nothing.
        groq_key = settings.groq_api_key.get_secret_value()
        llm = GroqProvider(
            AsyncGroq(api_key=groq_key, max_retries=12, timeout=60), settings.groq_model
        )
        print(f"LLM: Groq {settings.groq_model}")
    else:
        key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else None
        llm = ClaudeProvider(client=AsyncAnthropic(api_key=key) if key else None)
        print("LLM: Claude claude-opus-5-5")
    app = create_app(url, api_token=TOKEN)
    words: list[int] = []
    issues: list[str] = []
    passed = 0
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://shop") as http:
            shop = HttpShopClient("http://shop", TOKEN, client=http)
            for n, (lines, expected) in enumerate(SCRIPTS, 1):
                print(f"\nCall {n}")
                replies, s = await run_call(llm, shop, lines)
                words += [len(r.split()) for r in replies if r]
                issues += [i for r in replies for i in amount_issues(r)]
                if expected == "handoff":
                    ok = s.state is CallState.HANDOFF
                else:
                    cart = {(ln.product.name, ln.product.size): ln.qty for ln in s.cart.values()}
                    ok = s.state is CallState.CONFIRMED and cart == expected
                passed += ok
                print(f"  -> {'PASS' if ok else 'FAIL'} (state {s.state})")
    avg = statistics.mean(words)
    print(f"\nreplies: {len(words)}  avg words: {avg:.1f}  median: {statistics.median(words)}")
    print(f"amounts not spoken as rupees: {issues or 'none'}")
    print(f"calls with the expected outcome: {passed}/{len(SCRIPTS)}")
    return 0 if avg < 15 and not issues else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
