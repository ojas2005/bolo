"""Deletes call transcripts and latency traces 30 days after the call (BL-31, DPDP).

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


async def delete_expired(db: AsyncConnection[Any], days: int = RETENTION_DAYS) -> tuple[int, int]:
    """Returns (calls deleted, traces deleted)."""
    calls = await db.execute(
        "delete from calls where started_at < now() - make_interval(days => %s)", (days,)
    )
    traces = await db.execute(
        "delete from turn_traces where created_at < now() - make_interval(days => %s)", (days,)
    )
    return calls.rowcount, traces.rowcount


async def retention_loop(pool: AsyncConnectionPool[Any], every: float) -> None:
    while True:
        try:
            async with pool.connection() as db:
                calls, traces = await delete_expired(db)
            if calls or traces:
                log.info("retention: deleted %d calls and %d traces", calls, traces)
        except Exception:  # a failed run is retried next time; never take the API down
            log.exception("retention run failed")
        await asyncio.sleep(every)
