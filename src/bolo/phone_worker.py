"""One isolated LiveKit Agents job per inbound SIP call.

The SIP dispatch rule creates a separate room and starts this named worker. The
existing Conversation remains the voice pipeline for both browser and phone calls.
"""

import logging
import re

from livekit import rtc
from livekit.agents import AgentServer, AutoSubscribe, JobContext, cli

from bolo.config import Settings
from bolo.demo import _call
from bolo.llm.groq import GroqProvider
from bolo.pipeline.sarvam_tts import SarvamTts
from bolo.pipeline.warmup import warm_up
from bolo.sip_setup import AGENT_NAME

log = logging.getLogger(__name__)
server = AgentServer()


def caller_phone(participant: rtc.RemoteParticipant) -> str:
    """Read the Indian mobile caller ID required by the order API."""
    if participant.kind != rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
        raise ValueError("expected a SIP caller")
    raw = participant.attributes.get("sip.phoneNumber", "")
    number = re.sub(r"[\s-]", "", raw)
    match = re.fullmatch(r"(?:\+?91)?([6-9]\d{9})", number)
    if not match:
        raise ValueError("SIP caller needs a visible Indian mobile caller ID")
    return "+91" + match.group(1)


async def serve_call(ctx: JobContext) -> None:
    settings = Settings()
    if not (settings.groq_api_key and settings.sarvam_api_key and settings.shop_api_token):
        raise ValueError("set BOLO_GROQ_API_KEY, BOLO_SARVAM_API_KEY and BOLO_SHOP_API_TOKEN")
    llm = GroqProvider.from_key(
        settings.groq_api_key.get_secret_value(),
        settings.groq_model,
        reasoning_effort=settings.groq_reasoning_effort,
    )
    tts = SarvamTts(settings)
    try:
        fillers = await warm_up(llm, tts)
        await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)
        participant = await ctx.wait_for_participant(
            kind=rtc.ParticipantKind.PARTICIPANT_KIND_SIP
        )
        phone = caller_phone(participant)
        log.info("SIP caller joined room %s", ctx.room.name)
        await _call(
            settings,
            ctx.room,
            participant.identity,
            llm,
            tts,
            fillers,
            phone,
            "Bolo Kirana",
            stt_provider="sarvam",
            stt_mode=settings.sarvam_stt_mode,
            phone_path=True,
        )
    finally:
        await llm.aclose()
        await tts.aclose()


@server.rtc_session(agent_name=AGENT_NAME)
async def inbound_call(ctx: JobContext) -> None:
    await serve_call(ctx)


if __name__ == "__main__":
    cli.run_app(server)
