"""Real RTP echo latency and interruption, without models or external APIs."""

import asyncio
import secrets
import statistics
import time
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager

import httpx
import numpy as np
import pytest
from livekit import rtc

from bolo.config import Settings
from bolo.livekit import room_token
from bolo.pipeline.livekit_echo import echo_room
from bolo.pipeline.livekit_io import LiveKitAudioOut, caller_frames


@pytest.fixture
async def livekit_settings() -> Settings:
    settings = Settings()
    if not settings.livekit_url:
        pytest.skip("set BOLO_LIVEKIT_URL and credentials to run LiveKit audio integration tests")
    health_url = settings.livekit_url.replace("ws://", "http://", 1).replace(
        "wss://", "https://", 1
    )
    try:
        async with httpx.AsyncClient(timeout=2) as client:
            response = await client.get(health_url)
            response.raise_for_status()
    except httpx.HTTPError as exc:
        pytest.skip(f"LiveKit server does not answer at BOLO_LIVEKIT_URL: {exc}")
    return settings


def _incoming(room: rtc.Room) -> asyncio.Queue[rtc.Track]:
    incoming: asyncio.Queue[rtc.Track] = asyncio.Queue()

    @room.on("track_subscribed")
    def subscribed(
        track: rtc.Track,
        publication: rtc.RemoteTrackPublication,
        participant: rtc.RemoteParticipant,
    ) -> None:
        if track.kind == rtc.TrackKind.KIND_AUDIO:
            incoming.put_nowait(track)

    return incoming


@asynccontextmanager
async def _raw_echo(settings: Settings, name: str) -> AsyncIterator[rtc.Room]:
    """Baseline: republish native 48 kHz remote frames without pipeline framing."""
    room = rtc.Room()
    incoming = _incoming(room)

    async def echo() -> None:
        track = await incoming.get()
        stream = rtc.AudioStream(track)
        source = rtc.AudioSource(48000, 1, queue_size_ms=20)
        try:
            local = rtc.LocalAudioTrack.create_audio_track("raw-echo", source)
            await room.local_participant.publish_track(local)
            async for event in stream:
                await source.capture_frame(event.frame)
        finally:
            await stream.aclose()
            await source.aclose()

    await room.connect(*room_token(settings, name, "raw-echo"))
    task = asyncio.create_task(echo())
    try:
        yield room
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await room.disconnect()


def _tone(rate: int, samples: int) -> bytes:
    return (12000 * np.sin(2 * np.pi * 1000 * np.arange(samples) / rate)).astype(np.int16).tobytes()


def _rms(frame: rtc.AudioFrame) -> float:
    samples = np.frombuffer(frame.data, dtype=np.int16).astype(np.float64)
    return float(np.sqrt(np.mean(samples**2)))


async def _round_trips(settings: Settings, pipeline: bool) -> list[float]:
    name = "latency-" + secrets.token_hex(8)
    caller = rtc.Room()
    incoming = _incoming(caller)
    source = rtc.AudioSource(48000, 1, queue_size_ms=20)
    stream: rtc.AudioStream | None = None
    sender: asyncio.Task[None] | None = None
    sent: list[float] = []
    received: list[float] = []
    tone = _tone(48000, 480)
    echo = echo_room if pipeline else _raw_echo
    try:
        async with asyncio.timeout(15), echo(settings, name):
            await caller.connect(*room_token(settings, name, "caller"))
            local = rtc.LocalAudioTrack.create_audio_track("bursts", source)
            await caller.local_participant.publish_track(local)
            stream = rtc.AudioStream(await incoming.get(), sample_rate=48000, num_channels=1)

            async def send() -> None:
                started = time.perf_counter()
                # Continuous 10 ms frames: 0.5 s warmup, then nine 120 ms bursts,
                # 380 ms apart. Discard two warmup bursts from the median.
                for i in range(500):
                    phase = (i - 50) % 50
                    active = i >= 50 and phase < 12
                    if active and phase == 0:
                        sent.append(time.perf_counter())
                    await source.capture_frame(
                        rtc.AudioFrame(tone if active else bytes(960), 48000, 1, 480)
                    )
                    await asyncio.sleep(max(0, started + (i + 1) * 0.01 - time.perf_counter()))

            sender = asyncio.create_task(send())
            armed = True
            silent_samples = 0
            async for event in stream:
                is_tone = _rms(event.frame) > 2000
                if is_tone and armed:
                    armed = False
                    received.append(time.perf_counter())
                    if len(received) == 9:
                        break
                silent_samples = 0 if is_tone else silent_samples + event.frame.samples_per_channel
                if silent_samples >= 4800:  # re-arm after 100 ms, not a codec dropout
                    armed = True
            assert len(sent) == len(received) == 9, "missing or duplicated tone bursts"
            # Both paths use the same onset detector and actual send timestamps.
            return [1000 * (end - start) for start, end in zip(sent[2:], received[2:], strict=True)]
    finally:
        if sender:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)
        if stream:
            await stream.aclose()
        await caller.disconnect()
        await source.aclose()


async def test_livekit_echo_latency(livekit_settings: Settings) -> None:
    baseline = await _round_trips(livekit_settings, pipeline=False)
    pipeline = await _round_trips(livekit_settings, pipeline=True)
    raw_ms, pipeline_ms = statistics.median(baseline), statistics.median(pipeline)
    added_ms = pipeline_ms - raw_ms
    print(
        f"LiveKit median of 7 bursts: baseline={raw_ms:.1f} ms, "
        f"pipeline={pipeline_ms:.1f} ms, added={added_ms:.1f} ms; "
        f"baseline samples={baseline}, pipeline samples={pipeline}"
    )
    assert min(baseline + pipeline) > 0
    assert added_ms < 50, f"pipeline added {added_ms:.1f} ms (limit 50 ms)"


async def test_livekit_clear_during_echo(livekit_settings: Settings) -> None:
    name = "clear-" + secrets.token_hex(8)
    caller, agent = rtc.Room(), rtc.Room()
    incoming = _incoming(caller)
    source = rtc.AudioSource(48000, 1, queue_size_ms=20)
    stream: rtc.AudioStream | None = None
    tasks: list[asyncio.Task[None]] = []
    local_stream: rtc.AudioStream | None = None
    heard = asyncio.Event()
    clearing = asyncio.Event()
    cleared_at = 0.0
    last_tone_at = 0.0
    last_local_tone_at = 0.0
    first_local_tone_at = 0.0
    first_remote_tone_at = 0.0
    try:
        async with asyncio.timeout(12):
            await agent.connect(*room_token(livekit_settings, name, "agent"))
            await caller.connect(*room_token(livekit_settings, name, "caller"))
            async with LiveKitAudioOut(agent) as output:
                publication = next(iter(agent.local_participant.track_publications.values()))
                assert publication.track is not None
                local_stream = rtc.AudioStream(publication.track, sample_rate=16000, num_channels=1)
                local = rtc.LocalAudioTrack.create_audio_track("tone", source)
                await caller.local_participant.publish_track(local)
                stream = rtc.AudioStream(await incoming.get(), sample_rate=16000, num_channels=1)

                async def send() -> None:
                    while True:
                        await source.capture_frame(rtc.AudioFrame(_tone(48000, 480), 48000, 1, 480))
                        await asyncio.sleep(0.01)

                async def echo() -> None:
                    async with aclosing(caller_frames(agent, "caller")) as frames:
                        async for frame in frames:
                            if _rms(rtc.AudioFrame(frame, 16000, 1, 320)) > 2000:
                                # Queue a long echo from actual caller PCM so clear must
                                # interrupt a blocked play(), not just an idle source.
                                await output.play(frame * 100)
                                await clearing.wait()
                                # Keep the codec clock running to observe silence rather
                                # than mistaking an ended receive stream for a successful clear.
                                for _ in range(30):
                                    await output.play(bytes(640))
                                return

                async def receive() -> None:
                    nonlocal last_tone_at, first_remote_tone_at
                    assert stream is not None
                    async for event in stream:
                        if _rms(event.frame) > 2000:
                            last_tone_at = time.perf_counter()
                            if not first_remote_tone_at:
                                first_remote_tone_at = last_tone_at
                            heard.set()
                        if cleared_at and time.perf_counter() - cleared_at > 0.4:
                            return

                async def observe_source() -> None:
                    nonlocal first_local_tone_at, last_local_tone_at
                    assert local_stream is not None
                    async for event in local_stream:
                        if _rms(event.frame) > 2000:
                            last_local_tone_at = time.perf_counter()
                            if not first_local_tone_at:
                                first_local_tone_at = last_local_tone_at

                tasks = [asyncio.create_task(fn()) for fn in (send, echo, receive, observe_source)]
                await heard.wait()
                await asyncio.sleep(0.2)  # establish playback before barge-in
                cleared_at = time.perf_counter()
                await output.clear()
                clearing.set()
                await tasks[2]
                tail_ms = max(0, (last_tone_at - cleared_at) * 1000)
                local_tail_ms = max(0, (last_local_tone_at - cleared_at) * 1000)
                transit_ms = (first_remote_tone_at - first_local_tone_at) * 1000
                print(
                    f"LiveKit clear: source tail={local_tail_ms:.1f} ms, "
                    f"receiver tail={tail_ms:.1f} ms, measured transit={transit_ms:.1f} ms"
                )
                assert first_local_tone_at and first_remote_tone_at
                assert local_tail_ms <= 40, "source kept playing for more than two frames"
                # clear cannot recall RTP already sent or clear the remote jitter buffer.
                # Bound the received tail by measured one-way transit plus two frames.
                assert tail_ms <= max(0, transit_ms) + 40, "stale echo survived clear"
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if stream:
            await stream.aclose()
        if local_stream:
            await local_stream.aclose()
        await caller.disconnect()
        await agent.disconnect()
        await source.aclose()
