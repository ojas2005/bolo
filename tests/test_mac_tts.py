import asyncio
import shutil
import sys

import pytest

from bolo.pipeline.mac_tts import MacSayTts

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or not shutil.which("say"), reason="requires macOS say"
)


@pytest.mark.parametrize("voice", ["Rishi", "Lekha"])
async def test_say_pcm_chunks_and_event_loop(voice: str) -> None:
    ticks = 0

    async def tick() -> None:
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0.001)

    task = asyncio.create_task(tick())
    try:
        chunks = [chunk async for chunk in MacSayTts(voice).synthesize("Theek hai, aur kuch?")]
        assert chunks and all(len(chunk) == 640 for chunk in chunks)
        assert any(any(chunk) for chunk in chunks)
        assert ticks > 1
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_cancellation_kills_and_reaps_say(monkeypatch) -> None:
    from unittest.mock import AsyncMock, Mock

    started = asyncio.Event()

    async def communicate():
        started.set()
        await asyncio.Event().wait()

    process = Mock(returncode=None)
    process.communicate = communicate
    process.wait = AsyncMock()
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=process))
    stream = MacSayTts().synthesize("Theek hai.")
    task = asyncio.create_task(anext(stream))
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    process.kill.assert_called_once()
    process.wait.assert_awaited_once()
    await stream.aclose()
