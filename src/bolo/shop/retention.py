"""Deletes call transcripts, latency traces and messages after 30 days (BL-31/32).

Runs inside the shop API (see create_app's lifespan) once at startup and then hourly.
The window must match what the consent notice tells callers (dialogue.prompt.CONSENT_NOTICE).
"""

import asyncio
import logging
from typing import Any

from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

log = logging.getLogger(__name__)

RETENTION_DAYS = 30


async def delete_expired(
    db: AsyncConnection[Any], days: int = RETENTION_DAYS
) -> tuple[int, int, int]:
    """Returns (calls deleted, traces deleted, messages deleted)."""
    calls = await db.execute(
        "delete from calls where started_at < now() - make_interval(days => %s)", (days,)
    )
    traces = await db.execute(
        "delete from turn_traces where created_at < now() - make_interval(days => %s)", (days,)
    )
    messages = await db.execute(
        "delete from messages where created_at < now() - make_interval(days => %s)", (days,)
    )
    return calls.rowcount, traces.rowcount, messages.rowcount


async def retention_loop(pool: AsyncConnectionPool[Any], every: float) -> None:
    while True:
        try:
            async with pool.connection() as db:
                calls, traces, messages = await delete_expired(db)
            if calls or traces or messages:
                log.info(
                    "retention: deleted %d calls, %d traces and %d messages",
                    calls,
                    traces,
                    messages,
                )
        except Exception:  # a failed run is retried next time; never take the API down
            log.exception("retention run failed")
        await asyncio.sleep(every)
