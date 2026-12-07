"""Local browser voice demo: Streaming STT + Groq LLM + Sarvam (or macOS say)."""

import argparse
import asyncio
import logging
import secrets
import signal
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from contextlib import aclosing, asynccontextmanager
from datetime import UTC, datetime

import httpx
from groq import AsyncGroq
from livekit import rtc

from bolo.config import Settings
from bolo.dialogue.order import OrderSession
from bolo.dialogue.prompt import greeting, system_prompt
from bolo.dialogue.tools import HttpShopClient, OrderTools
from bolo.livekit import room_token
from bolo.llm.base import ChatTurn, LlmProvider, ToolRunner
from bolo.llm.groq import GroqProvider
from bolo.observability.sink import HttpTraceSink
from bolo.pipeline.denoise import Denoiser
from bolo.pipeline.fillers import FillerCache
from bolo.pipeline.groq_stt import GroqWhisperStt
from bolo.pipeline.livekit_io import LiveKitAudioOut, caller_frames
from bolo.pipeline.mac_tts import MacSayTts
from bolo.pipeline.orchestrator import Conversation
from bolo.pipeline.sarvam_stt import MODES, SarvamStt, catalog_keyterms
from bolo.pipeline.sarvam_tts import DEFAULT_SPEAKER, SarvamTts
from bolo.pipeline.stages import Tts
from bolo.pipeline.vad import SileroVad
from bolo.pipeline.warmup import warm_up

log = logging.getLogger(__name__)


async def _denoised_frames(frames: AsyncIterator[bytes]) -> AsyncGenerator[bytes]:
    denoiser = Denoiser()
    async for frame in frames:
        yield denoiser.process(frame)


class OrderLlm:
    """Give the provider fresh cart state without putting it in the spoken history."""

    def __init__(self, llm: LlmProvider, tools: OrderTools, *, hints: bool = False) -> None:
        self.llm, self.tools, self.hints = llm, tools, hints

    async def warm(self) -> None:
        await self.llm.warm()

    async def stream(
        self, system: str, history: Sequence[ChatTurn], tools: ToolRunner | None = None
    ) -> AsyncGenerator[str]:
        messages = list(history)
        if messages and messages[-1]["role"] == "user":
            line = messages[-1]["content"]
            hint = await self.tools.catalog_hint(line) if self.hints else ""
            note = "\n".join(part for part in (self.tools.state_note(), hint, line) if part)
            messages[-1] = ChatTurn(role="user", content=note)
        spoken = False
        async with aclosing(self.llm.stream(system, messages, tools)) as tokens:
            async for token in tokens:
                spoken = spoken or bool(token.strip())
                yield token
        if not spoken:
            # Seen with the demo model: a completed tool round can end with no speech.
            # Let Conversation give its normal retry prompt instead of just a filler.
            raise RuntimeError("LLM returned no spoken reply")


async def _call(
    settings: Settings,
    room: rtc.Room,
    identity: str,
    llm: LlmProvider,
    tts: Tts,
    fillers: FillerCache | None,
    phone: str,
    shop_name: str,
    stt_provider: str | None = None,
    stt_mode: str | None = None,
    phone_path: bool = False,
) -> None:
    assert settings.groq_api_key and settings.shop_api_token
    call_id = "demo-" + secrets.token_hex(12)
    started = datetime.now(UTC)
    shop = HttpShopClient(settings.shop_url, settings.shop_api_token.get_secret_value())
    sink = HttpTraceSink(settings.shop_url, settings.shop_api_token.get_secret_value())
    session = OrderSession(phone=phone, call_id=call_id)
    tools = OrderTools(session, shop)
    conversation: Conversation | None = None
    log.info("call %s joined: %s", call_id, identity)
    sarvam = (stt_provider or ("sarvam" if settings.sarvam_api_key else "groq")) == "sarvam"
    keyterms: list[str] = []
    if sarvam:
        try:
            keyterms = catalog_keyterms(await shop.products())
        except httpx.HTTPError:
            log.warning("call %s: catalog unavailable, STT runs without keyterms", call_id)
    try:
        async with (
            AsyncGroq(
                api_key=settings.groq_api_key.get_secret_value(), timeout=10, max_retries=1
            ) as client,
            LiveKitAudioOut(room) as output,
        ):
            conversation = Conversation(
                call_id=call_id,
                system=system_prompt(shop_name),
                llm=OrderLlm(llm, tools, hints=settings.catalog_hints),
                vad=SileroVad(),
                stt=(
                    SarvamStt(settings, mode=stt_mode, keyterms=keyterms)
                    if sarvam
                    else GroqWhisperStt(client)
                ),
                tts=tts,
                audio_out=output,
                tools=tools,
                greeting=greeting(shop_name),
                on_caller_turn=session.caller_turn,
                sink=sink,
                fillers=fillers,
            )
            async with aclosing(caller_frames(room, identity)) as frames:
                if settings.noise_suppression or phone_path:
                    async with aclosing(_denoised_frames(frames)) as cleaned:
                        await conversation.run(cleaned)
                else:
                    await conversation.run(frames)
    finally:
        try:
            if conversation:
                await shop.record_call(
                    call_id,
                    started,
                    datetime.now(UTC),
                    conversation.history,
                    conversation.notice_played,
                    session.order_id,
                )
                log.info("call %s saved; order=%s", call_id, session.order_id)
        finally:
            await shop.aclose()
            await sink.aclose()


@asynccontextmanager
async def demo_room(
    settings: Settings,
    name: str,
    *,
    voice: str = "Rishi",
    tts_provider: str | None = None,
    stt_provider: str | None = None,
    stt_mode: str | None = None,
    speaker: str = DEFAULT_SPEAKER,
    phone: str = "9999999999",
    shop_name: str = "Bolo Kirana",
) -> AsyncIterator[rtc.Room]:
    """Serve one caller at a time in this room, then wait for the next caller."""
    if not settings.groq_api_key or not settings.shop_api_token:
        raise ValueError("set BOLO_GROQ_API_KEY and BOLO_SHOP_API_TOKEN")
    url, token = room_token(settings, name, "agent-" + secrets.token_hex(8))
    room = rtc.Room()
    llm = GroqProvider.from_key(
        settings.groq_api_key.get_secret_value(),
        settings.groq_model,
        reasoning_effort=settings.groq_reasoning_effort,
    )
    tts_provider = tts_provider or ("sarvam" if settings.sarvam_api_key else "say")
    tts: SarvamTts | MacSayTts = (
        SarvamTts(settings, speaker) if tts_provider == "sarvam" else MacSayTts(voice)
    )
    calls: dict[str, asyncio.Task[None]] = {}
    fillers: FillerCache | None = None

    @room.on("track_subscribed")
    def subscribed(
        track: rtc.Track,
        publication: rtc.RemoteTrackPublication,
        participant: rtc.RemoteParticipant,
    ) -> None:
        if track.kind != rtc.TrackKind.KIND_AUDIO or calls:
            return
        identity = participant.identity
        task = asyncio.create_task(
            _call(
                settings,
                room,
                identity,
                llm,
                tts,
                fillers,
                phone,
                shop_name,
                stt_provider,
                stt_mode,
            )
        )
        calls[identity] = task

        def done(finished: asyncio.Task[None]) -> None:
            calls.pop(identity, None)
            if not finished.cancelled() and (error := finished.exception()):
                log.error("caller %s failed: %s", identity, error)

        task.add_done_callback(done)

    @room.on("participant_disconnected")
    def left(participant: rtc.RemoteParticipant) -> None:
        if task := calls.get(participant.identity):
            task.cancel()

    try:
        fillers = await warm_up(llm, tts)
        await room.connect(url, token)
        log.info("Agent joined %s; waiting for a caller", name)
        yield room
    finally:
        pending = list(calls.values())
        for task in pending:
            if not task.cancelling():
                task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        await room.disconnect()
        await llm.aclose()
        if isinstance(tts, SarvamTts):
            await tts.aclose()


async def _run(
    name: str,
    voice: str,
    phone: str,
    shop_name: str,
    tts: str | None,
    speaker: str,
    stt: str | None,
    stt_mode: str | None,
) -> None:
    stopped = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stopped.set)
    async with demo_room(
        Settings(),
        name,
        voice=voice,
        phone=phone,
        shop_name=shop_name,
        tts_provider=tts,
        stt_provider=stt,
        stt_mode=stt_mode,
        speaker=speaker,
    ) as room:
        room.on("disconnected", lambda *_: stopped.set())
        await stopped.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--room", default="demo")
    parser.add_argument("--voice", default="Rishi", help="installed macOS say voice (e.g. Lekha)")
    parser.add_argument("--tts", choices=("sarvam", "say"), help="default: sarvam when key is set")
    parser.add_argument("--stt", choices=("sarvam", "groq"), help="default: sarvam when key is set")
    parser.add_argument("--stt-mode", choices=MODES, help="Sarvam final transcript mode")
    parser.add_argument("--speaker", default=DEFAULT_SPEAKER, help="Sarvam Bulbul v4 persona")
    parser.add_argument("--phone", default="9999999999", help="demo customer phone for orders")
    parser.add_argument("--shop-name", default="Bolo Kirana")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    logging.getLogger("livekit").setLevel(logging.ERROR)
    asyncio.run(
        _run(
            args.room,
            args.voice,
            args.phone,
            args.shop_name,
            args.tts,
            args.speaker,
            args.stt,
            args.stt_mode,
        )
    )
