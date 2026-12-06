"""Saaras realtime recognition: one socket per call, with local manual endpointing."""

import asyncio
import base64
import json
from collections import Counter, deque
from collections.abc import AsyncIterator, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from urllib.parse import urlencode

import aiohttp

from bolo.config import Settings
from bolo.pipeline.stages import Transcript, Vad
from bolo.pipeline.vad import SileroVad

URL = "wss://api.sarvam.ai/speech-to-text-realtime/ws"
MODES = ("transcribe", "codemix", "translit")
# translit: on 17 real recordings, WER 3.4% vs codemix 54% and transcribe 84.5% (both write
# Devanagari) for ~15 ms more (end-to-final p50 412 vs 397 ms). Partials stay Devanagari.
DEFAULT_MODE = "translit"
MAX_KEYTERMS, MAX_KEYTERM_CHARS = 50, 64  # Saaras v4 limits; out of range ends the session


def catalog_keyterms(products: Iterable[Mapping[str, object]]) -> list[str]:
    """Brand spellings to bias Saaras towards ("Pillsbury", not "Thilsbury").

    Callers say brands, and brands are what STT mangles. The most-stocked brands come
    first so the 50-term cap drops the rarest; among equals, longer names first, since
    short everyday words ("Tide", "Lux") are the least likely to be misheard. Where the
    name extends the brand with a hyphen, use what callers say: "Parle-G Biscuits" gives
    "Parle-G", not "Parle".
    """
    counts: Counter[str] = Counter()
    for product in products:
        brand, first = product.get("brand"), str(product["name"]).split()[0]
        if brand:
            counts[first if first.startswith(f"{brand}-") else str(brand)] += 1
    ranked = sorted(counts, key=lambda term: (-counts[term], -len(term), term))
    return [term for term in ranked if len(term) <= MAX_KEYTERM_CHARS][:MAX_KEYTERMS]


@dataclass
class _Utterance:
    frames: list[bytes] = field(default_factory=list)
    ended: bool = False


class SarvamStt:
    """send() only runs VAD and buffers audio; reconnects never block barge-in.

    Keep unacknowledged utterances (including pre-roll) until their final arrives.
    Only one utterance is in flight, so session-local indices unambiguously reject
    duplicate/stale events. The next utterance buffers while a final is pending.
    A new socket starts its indices at zero and replays only unacknowledged audio.
    """

    def __init__(
        self,
        settings: Settings,
        vad: Vad | None = None,
        *,
        mode: str | None = None,
        url: str = URL,
        keepalive_interval: float = 20,
        retry_delays: tuple[float, ...] = (0.1, 0.3, 0.9),
        final_timeout: float = 10,
        close_timeout: float = 3,
        keyterms: Sequence[str] = (),
    ) -> None:
        if not settings.sarvam_api_key:
            raise ValueError("set BOLO_SARVAM_API_KEY")
        self.mode = mode or settings.sarvam_stt_mode
        if self.mode not in MODES:
            raise ValueError(f"Sarvam STT mode must be one of {MODES}")
        if not 0 < keepalive_interval < 60 or final_timeout <= 0:
            raise ValueError("keepalive must be inside 60 s and final timeout positive")
        if len(keyterms) > MAX_KEYTERMS or any(
            not term.strip() or len(term) > MAX_KEYTERM_CHARS for term in keyterms
        ):
            raise ValueError(f"at most {MAX_KEYTERMS} keyterms of 1-{MAX_KEYTERM_CHARS} chars")
        self._key = settings.sarvam_api_key
        query = dict(
            model="saaras:v4",
            language_code="hi-IN",
            mode=self.mode,
            endpointing="manual",
            sample_rate="16000",
            encoding="linear16",
        )
        if keyterms:
            query["keyterms"] = json.dumps(list(keyterms))  # a JSON array, not a CSV string
        self._url = url + "?" + urlencode(query)
        self._vad = vad if vad is not None else SileroVad()  # Same settings as Conversation.
        self._keepalive = keepalive_interval
        self._retry_delays, self._final_timeout = retry_delays, final_timeout
        self._close_timeout = close_timeout
        self._before: deque[bytes] = deque(maxlen=15)  # 300 ms including onset lag
        self._speech: _Utterance | None = None
        self._pending: deque[_Utterance] = deque()
        self._changed = asyncio.Event()
        self._output: asyncio.Queue[Transcript] = asyncio.Queue(256)
        self._worker: asyncio.Task[None] | None = None
        self._closed = False
        self._error: Exception | None = None
        self._failures = 0

    def _start(self) -> None:
        if self._worker is None:
            self._worker = asyncio.create_task(self._run())

    async def send(self, frame: bytes) -> None:
        if self._closed:
            raise RuntimeError("STT is closed")
        if self._error:
            raise self._error
        if len(frame) != 640:
            raise ValueError("expected 20 ms of 16 kHz mono 16-bit PCM")
        event = self._vad.push(frame)
        if self._speech is None:
            self._before.append(frame)
            if event == "speech_start":
                if len(self._pending) >= 8:
                    raise RuntimeError("Sarvam STT has too many pending utterances")
                self._speech = _Utterance(list(self._before))
                self._before.clear()
                self._pending.append(self._speech)
        else:
            self._speech.frames.append(frame)
            if len(self._speech.frames) > 3000:
                raise ValueError("Sarvam utterance exceeded 60 seconds")
            if event == "speech_end":
                self._speech.ended = True
                self._speech = None
        self._changed.set()
        self._start()

    async def results(self) -> AsyncIterator[Transcript]:
        self._start()
        assert self._worker is not None
        while True:
            # Wait for either a result or worker completion, including provider failure.
            result = asyncio.create_task(self._output.get())
            try:
                await asyncio.wait((result, self._worker), return_when=asyncio.FIRST_COMPLETED)
                if result.done():
                    yield result.result()
                elif self._worker.done() and self._output.empty():
                    if self._error:
                        raise self._error
                    return
            finally:
                result.cancel()
                await asyncio.gather(result, return_exceptions=True)

    async def close(self) -> None:
        self._closed = True
        if self._speech:
            self._speech.ended = True
            self._speech = None
        self._changed.set()
        if self._worker:
            try:
                # Drain pending finals, but never hold up a hang-up on a stalled provider.
                await asyncio.wait_for(asyncio.shield(self._worker), self._close_timeout)
            except TimeoutError:
                pass
            finally:
                self._worker.cancel()
                await asyncio.gather(self._worker, return_exceptions=True)
        self._before.clear()

    async def _run(self) -> None:
        session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10))
        try:
            while not self._closed or self._pending:
                ws: aiohttp.ClientWebSocketResponse | None = None
                try:
                    ws = await session.ws_connect(
                        self._url,
                        headers={"Api-Subscription-Key": self._key.get_secret_value()},
                        timeout=aiohttp.ClientWSTimeout(ws_close=1),
                    )
                    await self._serve(ws)
                    return
                except (aiohttp.ClientError, ConnectionError, TimeoutError, RuntimeError):
                    if self._failures >= len(self._retry_delays):
                        # Never expose response bodies, headers, or credentials in logs.
                        raise RuntimeError("Sarvam STT failed after reconnect attempts") from None
                    delay = self._retry_delays[self._failures]
                    self._failures += 1
                finally:
                    if ws is not None:
                        await ws.close()
                await asyncio.sleep(delay)
        except Exception as error:
            self._error = error
        finally:
            await session.close()
            self._pending.clear()

    async def _serve(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        loop = asyncio.get_running_loop()
        received = asyncio.create_task(ws.receive())
        active: _Utterance | None = None
        index, sent = 0, 0
        flushed = False
        deadline = float("inf")
        keepalive_at = loop.time() + self._keepalive
        try:
            while True:
                self._changed.clear()
                if received.done():
                    message = received.result()
                    if message.type in (
                        aiohttp.WSMsgType.CLOSE,
                        aiohttp.WSMsgType.CLOSED,
                        aiohttp.WSMsgType.ERROR,
                    ):
                        raise ConnectionError("Sarvam STT socket dropped")
                    if message.type == aiohttp.WSMsgType.TEXT:
                        data = message.json()
                        event = data.get("event")
                        if event == "session.end" or (event == "error" and data.get("is_fatal")):
                            raise RuntimeError("Sarvam STT session ended unexpectedly")
                        if event == "error":
                            # Even a nonfatal rejected audio chunk makes the transcript suspect.
                            raise RuntimeError("Sarvam STT rejected input")
                        if (
                            active is not None
                            and data.get("utterance_idx") == index
                            and event in ("transcript.partial", "transcript.final")
                        ):
                            final = event == "transcript.final"
                            self._output.put_nowait(Transcript(data["text"].strip(), final))
                            if final:
                                self._pending.popleft()
                                active = None
                                index += 1
                                self._failures = 0
                                deadline = float("inf")
                    received = asyncio.create_task(ws.receive())
                if active is None and self._pending:
                    active = self._pending[0]
                    sent, flushed = 0, False
                    await ws.send_json({"event": "speech_start"})
                if active is not None:
                    while sent < len(active.frames):
                        await ws.send_json(
                            {
                                "event": "audio_input",
                                "audio": base64.b64encode(active.frames[sent]).decode(),
                            }
                        )
                        sent += 1
                    if active.ended and not flushed:
                        await ws.send_json({"event": "speech_end"})
                        await ws.send_json({"event": "flush"})
                        flushed = True
                        deadline = loop.time() + self._final_timeout
                if self._closed and not self._pending:
                    await ws.send_json({"event": "end"})
                    return
                now = loop.time()
                if now >= deadline:
                    raise TimeoutError("Sarvam STT final timed out")
                if now >= keepalive_at:
                    # Audio, not just ping: also satisfies the server's no-audio idle limit.
                    if active is None:
                        await ws.send_json(
                            {"event": "audio_input", "audio": base64.b64encode(bytes(640)).decode()}
                        )
                    await ws.send_json({"event": "ping"})
                    keepalive_at = now + self._keepalive
                changed = asyncio.create_task(self._changed.wait())
                try:
                    await asyncio.wait(
                        (received, changed),
                        return_when=asyncio.FIRST_COMPLETED,
                        timeout=max(0, min(keepalive_at, deadline) - loop.time()),
                    )
                finally:
                    changed.cancel()
                    await asyncio.gather(changed, return_exceptions=True)
        finally:
            received.cancel()
            await asyncio.gather(received, return_exceptions=True)
