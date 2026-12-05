import logging

import httpx

from bolo.observability.trace import TurnTrace

log = logging.getLogger(__name__)


class HttpTraceSink:
    """Sends finished turn traces to the shop backend. Never raises: losing a trace must not
    break a call, so run `record` in a background task and let failures go to the log."""

    def __init__(self, base_url: str, token: str, client: httpx.AsyncClient | None = None):
        self._http = client or httpx.AsyncClient(base_url=base_url, timeout=2.0)
        self._http.headers["Authorization"] = f"Bearer {token}"

    async def record(self, trace: TurnTrace) -> None:
        body = {
            "call_id": trace.call_id,
            "turn_no": trace.turn_no,
            "interrupted": trace.interrupted,
            "marks": trace.marks_ms(),
        }
        try:
            r = await self._http.post("/traces", json=body)
            r.raise_for_status()
        except httpx.HTTPError as e:
            log.warning("dropped trace %s/%s: %s", trace.call_id, trace.turn_no, e)

    async def aclose(self) -> None:
        await self._http.aclose()
