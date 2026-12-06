"""PCM framing and queue semantics without a LiveKit server."""

import asyncio
from collections.abc import AsyncIterator
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from livekit import rtc

from bolo.pipeline.livekit_io import LiveKitAudioOut, _rechunk, caller_frames


@pytest.mark.parametrize("sizes", [[1, 3, 127, 641, 9], [1920], [639, 2, 3], [640]])
async def test_rechunk(sizes: list[int]) -> None:
    pcm = bytes(range(256)) * 25  # ten complete frames, with distinguishable samples

    async def chunks() -> AsyncIterator[bytes]:
        offset = 0
        i = 0
        while offset < len(pcm):
            size = sizes[i % len(sizes)]
            yield pcm[offset : offset + size]
            offset += size
            i += 1

    frames = [frame async for frame in _rechunk(chunks(), 640)]
    assert all(len(frame) == 640 for frame in frames)
    assert b"".join(frames) == pcm


async def test_rechunk_final_frame() -> None:
    async def chunks() -> AsyncIterator[bytes]:
        yield b"\x01\x02" * 321

    frames = [frame async for frame in _rechunk(chunks(), 640)]
    assert frames == [b"\x01\x02" * 320, b"\x01\x02" + bytes(638)]


class FakeSource:
    def __init__(self, sample_rate: int, num_channels: int, queue_size_ms: int) -> None:
        assert num_channels == 1
        assert queue_size_ms == 20
        self.sample_rate = sample_rate
        self.queue: asyncio.Queue[rtc.AudioFrame] = asyncio.Queue(maxsize=1)
        self.frames: list[rtc.AudioFrame] = []
        self.blocked = asyncio.Event()
        self.clears = 0
        self.closed = False

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        if self.queue.full():
            self.blocked.set()
        await self.queue.put(frame)
        self.frames.append(frame)

    def clear_queue(self) -> None:
        self.clears += 1
        while not self.queue.empty():
            self.queue.get_nowait()

    async def wait_for_playout(self) -> None:
        self.clear_queue()

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture
def output(monkeypatch: pytest.MonkeyPatch) -> LiveKitAudioOut:
    monkeypatch.setattr(rtc, "AudioSource", FakeSource)
    return LiveKitAudioOut(Mock(spec=rtc.Room), sample_rate=24000)


async def test_output_framing(output: LiveKitAudioOut) -> None:
    source = output._source
    pcm = bytes(range(256)) * 15  # four 20 ms frames at 24 kHz
    received = bytearray()

    async def consume() -> None:
        for _ in range(4):
            frame = await source.queue.get()
            assert (frame.sample_rate, frame.num_channels, frame.samples_per_channel) == (
                24000,
                1,
                480,
            )
            received.extend(frame.data)

    consumer = asyncio.create_task(consume())
    async with asyncio.timeout(1):
        for start, end in [(0, 1), (1, 907), (907, 2501), (2501, len(pcm))]:
            await output.play(pcm[start:end])
        await consumer
    assert received == pcm
    assert output._pending == b""
    await output.aclose()
    assert source.closed


async def test_backpressure_and_clear(output: LiveKitAudioOut) -> None:
    source = output._source
    playing = asyncio.create_task(output.play(b"\x11\x22" * 480 * 100 + b"\x33"))
    async with asyncio.timeout(1):
        await source.blocked.wait()
        assert not playing.done()
        assert source.queue.qsize() == 1
        # Also invalidate a play call already waiting for the first one to finish.
        waiting = asyncio.create_task(output.play(b"\x44\x55" * 480))
        await asyncio.sleep(0)
        await output.clear()
        await asyncio.gather(playing, waiting)
    assert source.queue.empty()
    assert output._pending == b""
    assert len(source.frames) == 2  # one queued plus the in-flight frame, not the whole chunk
    await output.play(b"\x66\x77" * 480)
    assert bytes(source.queue.get_nowait().data) == b"\x66\x77" * 480
    await output.aclose()


async def test_partial_clear_and_flush(output: LiveKitAudioOut) -> None:
    await output.play(b"\x11")
    await output.clear()
    await output.play(b"\x22\x33")
    await output.flush()
    assert bytes(output._source.frames[-1].data) == b"\x22\x33" + bytes(958)
    await output.play(b"\x44")
    with pytest.raises(ValueError, match="incomplete"):
        await output.flush()
    await output.aclose()
    with pytest.raises(RuntimeError, match="closed"):
        await output.play(bytes(960))


async def test_cancel_blocked_play_then_clear(output: LiveKitAudioOut) -> None:
    playing = asyncio.create_task(output.play(bytes(960 * 100)))
    await output._source.blocked.wait()
    playing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await playing
    await output.clear()
    assert output._source.queue.empty()
    await output.aclose()


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("identity", [None, "caller"])
async def test_caller_selection_and_stream_options(
    monkeypatch: pytest.MonkeyPatch, existing: bool, identity: str | None
) -> None:
    handlers = {}
    track = SimpleNamespace(kind=rtc.TrackKind.KIND_AUDIO)
    publication = SimpleNamespace(track=track)
    caller = SimpleNamespace(identity="caller", track_publications={"audio": publication})
    room = Mock(spec=rtc.Room)
    room.remote_participants = {"caller": caller} if existing else {}
    room.on.side_effect = lambda event, callback: handlers.update({event: callback})
    room.isconnected.return_value = True
    closed = False

    class Stream:
        def __init__(self, selected: object, **kwargs: int) -> None:
            assert selected is track
            assert kwargs == {"sample_rate": 16000, "num_channels": 1, "frame_size_ms": 20}

        async def __aiter__(self) -> AsyncIterator[object]:
            for size in [100, 700, 480]:
                yield SimpleNamespace(frame=SimpleNamespace(data=bytes(size)))

        async def aclose(self) -> None:
            nonlocal closed
            closed = True

    monkeypatch.setattr(rtc, "AudioStream", Stream)

    async def read() -> list[bytes]:
        return [frame async for frame in caller_frames(room, identity)]

    task = asyncio.create_task(read())
    await asyncio.sleep(0)
    if not existing:
        if identity:
            handlers["track_subscribed"](track, publication, SimpleNamespace(identity="other"))
            assert not task.done()
        handlers["track_subscribed"](track, publication, caller)
    assert await task == [bytes(640), bytes(640)]
    assert closed
    assert room.off.call_count == 2


async def test_publication_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rtc, "AudioSource", FakeSource)
    create_track = Mock(return_value=object())
    monkeypatch.setattr(rtc.LocalAudioTrack, "create_audio_track", create_track)
    local = SimpleNamespace(
        publish_track=AsyncMock(return_value=SimpleNamespace(sid="agent-track")),
        unpublish_track=AsyncMock(),
    )
    room = Mock(spec=rtc.Room, local_participant=local)
    async with LiveKitAudioOut(room) as output:
        assert output._source.sample_rate == 16000
        await output.play(bytes(640))
        with pytest.raises(RuntimeError, match="already started"):
            await output.__aenter__()
    create_track.assert_called_once()
    local.publish_track.assert_awaited_once_with(create_track.return_value)
    local.unpublish_track.assert_awaited_once_with("agent-track")
    assert output._source.closed
    await output.aclose()
    local.unpublish_track.assert_awaited_once()


async def test_waiting_caller_disconnects() -> None:
    handlers = {}
    room = Mock(spec=rtc.Room, remote_participants={})
    room.on.side_effect = lambda event, callback: handlers.update({event: callback})

    async def read() -> list[bytes]:
        return [frame async for frame in caller_frames(room)]

    task = asyncio.create_task(read())
    await asyncio.sleep(0)
    handlers["disconnected"](rtc.DisconnectReason.CLIENT_INITIATED)
    assert await task == []
    assert room.off.call_count == 2
