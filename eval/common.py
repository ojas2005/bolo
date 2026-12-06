"""Shared in-process backend and real prompt/tool loop for scripted evals."""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

import httpx
import psycopg
from anthropic import AsyncAnthropic
from groq import AsyncGroq

from bolo.config import Settings
from bolo.dialogue.order import CallState, OrderSession
from bolo.dialogue.prompt import greeting, system_prompt
from bolo.dialogue.tools import HttpShopClient, OrderTools, ShopClient
from bolo.llm import ChatTurn, LlmProvider
from bolo.llm.claude import ClaudeProvider
from bolo.llm.groq import GroqProvider
from bolo.shop.app import create_app
from bolo.shop.db import drop_all

SHOP = "Sharma Kirana Store"
TOKEN = "eval-token"


@dataclass
class CallResult:
    session: OrderSession = field(
        default_factory=lambda: OrderSession("+919876543210", call_id=f"eval-{uuid4()}")
    )
    transcript: list[ChatTurn] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    # Current providers do not expose streamed usage; never estimate billable tokens.
    tokens: dict[str, int] | None = None
    # Agreeing replies the simulated caller added after its script (see run_call).
    extra_turns: int = 0

    @property
    def message_taken(self) -> bool:
        return any(c["name"] == "take_message" and not c["is_error"] for c in self.tool_calls)


class RecordedTools(OrderTools):
    def __init__(self, result: CallResult, shop: ShopClient) -> None:
        super().__init__(result.session, shop)
        self.result = result

    async def run(self, name: str, args: object) -> tuple[str, bool]:
        content, is_error = await super().run(name, args)
        self.result.tool_calls.append(
            {"name": name, "args": args, "result": content, "is_error": is_error}
        )
        return content, is_error


MAX_EXTRA_TURNS = 2
AGREE = "Haan, sahi hai."


async def run_call(
    llm: LlmProvider, shop: ShopClient, lines: list[str], result: CallResult | None = None
) -> CallResult:
    result = result or CallResult()
    hints = Settings().catalog_hints
    session = result.session
    tools = RecordedTools(result, shop)
    history: list[ChatTurn] = [
        {"role": "user", "content": "(call connected)"},
        {"role": "assistant", "content": greeting(SHOP)},
    ]
    result.transcript.extend(history)

    async def say(line: str) -> str:
        session.caller_turn()
        hint = await tools.catalog_hint(line) if hints else ""
        note = "\n".join(part for part in (tools.state_note(), hint, line) if part)
        history.append({"role": "user", "content": note})
        result.transcript.append({"role": "user", "content": line})
        reply: ChatTurn = {"role": "assistant", "content": ""}
        result.transcript.append(reply)
        async for text in llm.stream(system_prompt(SHOP), history, tools):
            reply["content"] += text
        history.append({"role": "assistant", "content": reply["content"] or "..."})
        print(f"  caller: {line}\n  agent:  {reply['content']}")
        return reply["content"]

    reply = ""
    for line in lines:
        reply = await say(line)
        if session.state in (CallState.CONFIRMED, CallState.HANDOFF):
            return result
    # A real caller answers a repeated "sahi hai?" too: if the script ran out while the order
    # waits on confirmation, agree (at most twice). Scoring is unchanged and extra_turns is
    # recorded, so an agent that keeps re-asking still shows up in the results.
    while (
        result.extra_turns < MAX_EXTRA_TURNS
        and session.state in (CallState.READ_BACK, CallState.FULFILMENT)
        and "?" in reply
    ):
        result.extra_turns += 1
        reply = await say(AGREE)
    return result


@asynccontextmanager
async def eval_backend(groq_retries: int = 12) -> AsyncIterator[tuple[LlmProvider, HttpShopClient]]:
    settings = Settings()
    url = os.environ.get("BOLO_EVAL_DATABASE_URL")
    if not url or url == settings.database_url:
        raise ValueError(
            "Set BOLO_EVAL_DATABASE_URL to a throwaway database (it is wiped each run)."
        )
    async with await psycopg.AsyncConnection.connect(url, autocommit=True) as c:
        await drop_all(c)
    llm: LlmProvider
    client: AsyncGroq | AsyncAnthropic
    if settings.groq_api_key:
        client = AsyncGroq(
            api_key=settings.groq_api_key.get_secret_value(), max_retries=groq_retries, timeout=60
        )
        llm = GroqProvider(
            client, settings.groq_model, reasoning_effort=settings.groq_reasoning_effort
        )
        print(f"LLM: Groq {settings.groq_model}")
    else:
        key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else None
        client = AsyncAnthropic(api_key=key)
        llm = ClaudeProvider(client=client)
        print("LLM: Claude claude-opus-5-5")
    async with client:
        app = create_app(url, api_token=TOKEN)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://shop") as http:
                yield llm, HttpShopClient("http://shop", TOKEN, client=http)
