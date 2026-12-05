"""Opens the provider connections while the phone is still ringing (BL-19).

The STT stream is opened by its own constructor before the call is answered, so this
covers the LLM (a free request leaves a TLS connection in the pool) and TTS (building
the filler cache opens its socket and caches the acknowledgements in one go).
"""

import asyncio
import logging
from collections.abc import Sequence

from bolo.llm.base import LlmProvider
from bolo.pipeline.fillers import APOLOGY, DEFAULT_FILLERS, FillerCache
from bolo.pipeline.stages import Tts

log = logging.getLogger(__name__)


async def warm_up(
    llm: LlmProvider, tts: Tts, filler_texts: Sequence[str] = DEFAULT_FILLERS
) -> FillerCache | None:
    """Warms the LLM and TTS in parallel. Never raises for a provider error: a cold first
    turn beats a call that never connects. Returns the filler cache, or None without one."""
    warmed, fillers = await asyncio.gather(
        llm.warm(), _cache(tts, filler_texts), return_exceptions=True
    )
    for what, result in (("LLM", warmed), ("TTS", fillers)):
        if isinstance(result, BaseException) and not isinstance(result, Exception):
            raise result  # cancellation and other non-errors keep propagating
        if isinstance(result, Exception):
            log.warning("warm-up: %s failed, first turn may be slower: %r", what, result)
    return fillers if isinstance(fillers, FillerCache) else None


async def _cache(tts: Tts, texts: Sequence[str]) -> FillerCache:
    # Cache the emergency line first, so a later warm-up failure cannot discard it.
    apology = tuple([chunk async for chunk in tts.synthesize(APOLOGY)])
    try:
        cache = await FillerCache.build(tts, texts)
    except Exception:
        log.warning("warm-up: filler synthesis failed; keeping the apology", exc_info=True)
        cache = FillerCache([()])
    cache.apology = apology
    return cache
