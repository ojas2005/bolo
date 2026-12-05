import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager


class OrderEvents:
    """Fans out "order N changed" to every open dashboard stream.

    shortcut: in-process only, so it needs a single uvicorn worker; switch to Postgres
    LISTEN/NOTIFY when the backend runs more than one process.
    """

    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue[int]] = set()

    def publish(self, order_id: int) -> None:
        for q in self._subscribers:
            if not q.full():  # a stuck client misses events instead of growing memory
                q.put_nowait(order_id)

    @asynccontextmanager
    async def subscribe(self) -> AsyncIterator[asyncio.Queue[int]]:
        q: asyncio.Queue[int] = asyncio.Queue(maxsize=100)
        self._subscribers.add(q)
        try:
            yield q
        finally:
            self._subscribers.discard(q)
