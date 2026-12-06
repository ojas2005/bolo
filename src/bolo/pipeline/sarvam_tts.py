"""Persistent Bulbul WebSocket, with sample-aligned 20 ms PCM playout."""

import asyncio
import base64
import struct
from collections.abc import AsyncGenerator
from typing import Any

import aiohttp

from bolo.config import Settings

URL = "wss://api.sarvam.ai/text-to-speech/ws?model=bulbul:v4-flash&send_completion_event=true"
# Romanised milk/price reply probed with three shubh_enhi personas, simran_hi_assistant
# and ritu_hi_customer. Banking gave 83 ms first audio and a concise 4.61 s reply;
# its support style fits ordering. Configurable: naturalness still needs a human ear.
DEFAULT_SPEAKER = "shubh_enhi_banking"
FRAME_BYTES = 640
FADE_SAMPLES = 80  # 5 ms at 16 kHz


def _fade(pcm: bytearray, *, start: bool) -> None:
    count = min(FADE_SAMPLES, len(pcm) // 2)
    offset = 0 if start else len(pcm) - count * 2
    samples = struct.unpack_from(f"<{count}h", pcm, offset)
    # Live probes had silent starts; banking/companion/assistant/customer also ended
    # in silence, but ads had a 38-LSB tail. Skip near-silent edges; otherwise ramp
    # only the outermost 5 ms to zero (including for other configurable speakers).
    if not samples or max(map(abs, samples)) <= 32:
        return
    for i, sample in enumerate(samples):
        gain = (i if start else count - 1 - i) / max(1, count - 1)
        struct.pack_into("<h", pcm, offset + i * 2, round(sample * gain))


class SarvamTts:
    """One phrase at a time. Use aclosing() on early exit, and aclose() at call shutdown.

    The reader observes remote closes even while idle. Its bounded queue buffers server
    bursts; Conversation's existing audio queue remains the playout jitter buffer.
    """

    def __init__(
        self,
        settings: Settings,
        speaker: str = DEFAULT_SPEAKER,
        *,
        url: str = URL,
        ping_interval: float = 20,
        receive_timeout: float = 15,
    ) -> None:
        if not settings.sarvam_api_key:
            raise ValueError("set BOLO_SARVAM_API_KEY")
        self._key = settings.sarvam_api_key
        self.speaker = speaker
        self._url = url
        self._ping_interval = ping_interval
        self._receive_timeout = receive_timeout
        self._session: aiohttp.ClientSession | None = None
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._reader: asyncio.Task[None] | None = None
        self._pinger: asyncio.Task[None] | None = None
        self._messages: asyncio.Queue[dict[str, Any] | Exception | None] = asyncio.Queue(8)
        self._lock = asyncio.Lock()
        self._closed = False

    async def _disconnect(self) -> None:
        tasks = [task for task in (self._reader, self._pinger) if task is not None]
        self._reader = self._pinger = None
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self._ws:
            await self._ws.close()
            self._ws = None

    async def aclose(self) -> None:
        self._closed = True
        await self._disconnect()
        if self._session:
            await self._session.close()
            self._session = None

    async def _connect(self) -> aiohttp.ClientWebSocketResponse:
        if self._closed:
            raise RuntimeError("Sarvam TTS is closed")
        if self._ws is not None and not self._ws.closed:
            return self._ws
        await self._disconnect()
        if self._session is None:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10))
        ws = await self._session.ws_connect(
            self._url,
            headers={"Api-Subscription-Key": self._key.get_secret_value()},
            timeout=aiohttp.ClientWSTimeout(ws_close=1),
        )
        self._ws = ws
        self._messages = asyncio.Queue(8)
        await ws.send_json(
            {
                "type": "config",
                "data": {
                    "language_code": "hi-IN",
                    "speaker": self.speaker,
                    "speech_sample_rate": 16000,
                    "output_audio_codec": "linear16",
                    "min_buffer_size": 30,
                },
            }
        )
        self._reader = asyncio.create_task(self._read(ws))
        self._pinger = asyncio.create_task(self._ping(ws))
        return ws

    async def _read(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        try:
            async for message in ws:
                if message.type == aiohttp.WSMsgType.TEXT:
                    await self._messages.put(message.json())
                elif message.type == aiohttp.WSMsgType.ERROR:
                    raise RuntimeError("Sarvam WebSocket transport failed") from ws.exception()
        except Exception as error:
            await self._messages.put(error)
        await self._messages.put(None)

    async def _ping(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        try:
            while True:
                await asyncio.sleep(self._ping_interval)
                await ws.send_json({"type": "ping"})
        except (aiohttp.ClientError, ConnectionError):
            await ws.close()  # next phrase reconnects; an active phrase raises

    async def synthesize(self, text: str) -> AsyncGenerator[bytes]:
        if len(text) > 2500:
            raise ValueError("Sarvam phrases must be at most 2500 characters")
        if not text.strip():
            return
        async with self._lock:
            complete = False
            try:
                ws = await self._connect()
                await ws.send_json({"type": "text", "data": {"text": text}})
                await ws.send_json({"type": "flush"})
                pending = bytearray()
                first = True
                while True:
                    async with asyncio.timeout(self._receive_timeout):
                        message = await self._messages.get()
                    if message is None:
                        raise RuntimeError("Sarvam closed before phrase completion")
                    if isinstance(message, Exception):
                        raise message
                    data = message.get("data", {})
                    if message["type"] == "error":
                        raise RuntimeError(f"Sarvam {data.get('code')}: {data.get('message')}")
                    if message["type"] == "event" and data.get("event_type") == "final":
                        break
                    if message["type"] != "audio":
                        continue
                    if data.get("content_type") != "audio/pcm":
                        raise ValueError("Sarvam did not return PCM")
                    pending.extend(base64.b64decode(data["audio"], validate=True))
                    # Keep 5 ms for the final fade, even across frame/message boundaries.
                    # Never pad a message: its last byte may be half of the next sample.
                    while len(pending) >= FRAME_BYTES + FADE_SAMPLES * 2:
                        frame = pending[:FRAME_BYTES]
                        del pending[:FRAME_BYTES]
                        if first:
                            _fade(frame, start=True)
                            first = False
                        yield bytes(frame)
                if len(pending) % 2:
                    raise ValueError("Sarvam ended with an incomplete PCM sample")
                if first:
                    _fade(pending, start=True)
                _fade(pending, start=False)
                for offset in range(0, len(pending), FRAME_BYTES):
                    yield bytes(pending[offset : offset + FRAME_BYTES]).ljust(FRAME_BYTES, b"\0")
                complete = True
            finally:
                # There is no cancel message. Discard the socket and its reader queue even
                # if final arrived while the consumer was blocked on playout.
                if not complete:
                    await self._disconnect()
