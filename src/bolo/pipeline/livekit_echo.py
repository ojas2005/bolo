"""A frame-for-frame echo participant; no models, framing or resampling pipeline."""

import argparse
import asyncio
import logging
import secrets
import signal
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from livekit import rtc

from bolo.config import Settings
from bolo.livekit import room_token

logger = logging.getLogger(__name__)


async def _echo(room: rtc.Room, track: rtc.Track) -> None:
    stream = rtc.AudioStream(track)
    source = rtc.AudioSource(48000, 1)
    local = rtc.LocalAudioTrack.create_audio_track(f"echo-{track.sid}", source)
    publication: rtc.LocalTrackPublication | None = None
    try:
        publication = await room.local_participant.publish_track(local)
        async for event in stream:
            await source.capture_frame(event.frame)
    finally:
        await stream.aclose()
        if publication and room.isconnected():
            await room.local_participant.unpublish_track(publication.sid)
        await source.aclose()


@asynccontextmanager
async def echo_room(settings: Settings, name: str) -> AsyncIterator[rtc.Room]:
    """Keep one echo track per subscribed audio track; release everything on exit."""
    url, token = room_token(settings, name, "echo-" + secrets.token_hex(8))
    room = rtc.Room()
    tasks: dict[str, asyncio.Task[None]] = {}

    @room.on("track_subscribed")
    def subscribed(
        track: rtc.Track,
        publication: rtc.RemoteTrackPublication,
        participant: rtc.RemoteParticipant,
    ) -> None:
        if track.kind == rtc.TrackKind.KIND_AUDIO:
            task = asyncio.create_task(_echo(room, track))
            tasks[track.sid] = task

            def done(finished: asyncio.Task[None]) -> None:
                tasks.pop(track.sid, None)
                if not finished.cancelled() and (error := finished.exception()):
                    logger.error("Echo track failed: %s", error)

            task.add_done_callback(done)

    @room.on("track_unsubscribed")
    def unsubscribed(
        track: rtc.Track,
        publication: rtc.RemoteTrackPublication,
        participant: rtc.RemoteParticipant,
    ) -> None:
        if task := tasks.get(track.sid):
            task.cancel()

    try:
        await room.connect(url, token)
        yield room
    finally:
        pending = list(tasks.values())
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        await room.disconnect()


async def _run(name: str) -> None:
    stopped = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stopped.set)
    async with echo_room(Settings(), name) as room:
        room.on("disconnected", lambda *_: stopped.set())
        logger.info("Echo joined %s; Ctrl-C to leave", name)
        await stopped.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--room", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    asyncio.run(_run(args.room))
