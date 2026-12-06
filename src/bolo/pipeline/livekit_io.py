"""LiveKit transport for the pipeline's mono, signed 16-bit PCM contracts."""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing
from types import TracebackType

from livekit import rtc

FRAME_MS = 20
INPUT_RATE = 16000
INPUT_BYTES = 640


async def _rechunk(chunks: AsyncIterator[bytes], frame_bytes: int) -> AsyncGenerator[bytes]:
    """Keep byte order across arbitrary boundaries; pad the final frame with silence."""
    pending = bytearray()
    async for chunk in chunks:
        pending.extend(chunk)
        while len(pending) >= frame_bytes:
            yield bytes(pending[:frame_bytes])
            del pending[:frame_bytes]
    if pending:
        yield bytes(pending).ljust(frame_bytes, b"\0")


async def _caller_track(room: rtc.Room, identity: str | None) -> rtc.Track | None:
    selected: asyncio.Future[rtc.Track | None] = asyncio.get_running_loop().create_future()

    def subscribed(
        track: rtc.Track,
        publication: rtc.RemoteTrackPublication,
        participant: rtc.RemoteParticipant,
    ) -> None:
        if (
            not selected.done()
            and track.kind == rtc.TrackKind.KIND_AUDIO
            and (identity is None or participant.identity == identity)
        ):
            selected.set_result(track)

    def disconnected(reason: rtc.DisconnectReason) -> None:
        if not selected.done():
            selected.set_result(None)

    room.on("track_subscribed", subscribed)
    room.on("disconnected", disconnected)
    try:
        for participant in room.remote_participants.values():
            for publication in participant.track_publications.values():
                if publication.track:
                    subscribed(publication.track, publication, participant)
        if not room.isconnected() and not selected.done():
            selected.set_result(None)
        return await selected
    finally:
        room.off("track_subscribed", subscribed)
        room.off("disconnected", disconnected)


async def caller_frames(
    room: rtc.Room, participant_identity: str | None = None
) -> AsyncGenerator[bytes]:
    """Read the selected caller (or first remote audio track), including a later arrival.

    Connect with auto-subscribe enabled (the SDK default). The SDK resamples and mixes
    to 16 kHz mono; re-chunking guarantees 640 bytes even if native frame sizes vary.
    An incomplete final frame is padded with silence. Close the iterator on early exit.
    """
    track = await _caller_track(room, participant_identity)
    if track is None:
        return
    stream = rtc.AudioStream(track, sample_rate=INPUT_RATE, num_channels=1, frame_size_ms=FRAME_MS)

    async def chunks() -> AsyncIterator[bytes]:
        async for event in stream:
            yield bytes(event.frame.data)

    try:
        async with aclosing(_rechunk(chunks(), INPUT_BYTES)) as frames:
            async for frame in frames:
                yield frame
    finally:
        await stream.aclose()


class LiveKitAudioOut:
    """One published agent track with one 20 ms frame of native queue capacity.

    Use as an async context manager. play() retains a partial frame across calls;
    flush() pads the final frame and waits for playout at an utterance boundary.
    clear() invalidates in-progress/waiting play calls and discards the partial frame.
    Audio already sent over the network cannot be recalled.
    """

    def __init__(self, room: rtc.Room, sample_rate: int = INPUT_RATE) -> None:
        if sample_rate <= 0 or sample_rate % 50:
            raise ValueError("sample_rate must contain an integral number of samples per 20 ms")
        self._room = room
        self._sample_rate = sample_rate
        self._frame_bytes = sample_rate // 50 * 2
        self._source = rtc.AudioSource(sample_rate, 1, queue_size_ms=FRAME_MS)
        self._publication: rtc.LocalTrackPublication | None = None
        self._pending = b""
        self._generation = 0
        self._lock = asyncio.Lock()
        self._closed = False

    async def __aenter__(self) -> "LiveKitAudioOut":
        if self._closed or self._publication is not None:
            raise RuntimeError("audio output is already started or closed")
        track = rtc.LocalAudioTrack.create_audio_track("agent-audio", self._source)
        try:
            self._publication = await self._room.local_participant.publish_track(track)
        except BaseException:
            await self.aclose()
            raise
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def play(self, chunk: bytes) -> None:
        generation = self._generation
        async with self._lock:
            if self._closed:
                raise RuntimeError("audio output is closed")
            if generation != self._generation:
                return
            data, self._pending = self._pending + chunk, b""
            offset = 0
            while offset + self._frame_bytes <= len(data):
                await self._source.capture_frame(
                    rtc.AudioFrame(
                        data[offset : offset + self._frame_bytes],
                        self._sample_rate,
                        1,
                        self._frame_bytes // 2,
                    )
                )
                if generation != self._generation:
                    return
                offset += self._frame_bytes
            self._pending = data[offset:]

    async def flush(self) -> None:
        """Finish a stream of chunks; odd byte counts are incomplete PCM samples."""
        if len(self._pending) % 2:
            raise ValueError("incomplete 16-bit PCM sample")
        if self._pending:
            await self.play(bytes(self._frame_bytes - len(self._pending)))
        await self._source.wait_for_playout()

    async def clear(self) -> None:
        self._generation += 1
        self._pending = b""
        self._source.clear_queue()
        # A capture already submitted to the SDK can complete after the first clear.
        # Let that single frame finish, then discard it before allowing new playback.
        async with self._lock:
            self._source.clear_queue()

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            await self.clear()
            if self._publication and self._room.isconnected():
                await self._room.local_participant.unpublish_track(self._publication.sid)
        finally:
            await self._source.aclose()
