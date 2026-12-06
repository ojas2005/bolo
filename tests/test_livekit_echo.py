"""Real two-way RTP audio; skips only when the configured server is unavailable."""

import asyncio
import secrets
import time

import httpx
import numpy as np
import pytest
from livekit import rtc

from bolo.config import Settings
from bolo.livekit import room_token
from bolo.pipeline.livekit_echo import echo_room


async def test_livekit_echo_440hz() -> None:
    settings = Settings()
    if not settings.livekit_url:
        pytest.skip(
            "set BOLO_LIVEKIT_URL and credentials to run the LiveKit audio integration test"
        )
    health_url = settings.livekit_url.replace("ws://", "http://", 1).replace(
        "wss://", "https://", 1
    )
    try:
        async with httpx.AsyncClient(timeout=2) as client:
            response = await client.get(health_url)
            response.raise_for_status()
    except httpx.HTTPError as exc:
        pytest.skip(f"LiveKit server does not answer at BOLO_LIVEKIT_URL: {exc}")

    name = "echo-test-" + secrets.token_hex(8)
    url, token = room_token(settings, name, "tone-" + secrets.token_hex(8))
    caller = rtc.Room()
    incoming: asyncio.Queue[rtc.Track] = asyncio.Queue()

    @caller.on("track_subscribed")
    def subscribed(
        track: rtc.Track,
        publication: rtc.RemoteTrackPublication,
        participant: rtc.RemoteParticipant,
    ) -> None:
        if track.kind == rtc.TrackKind.KIND_AUDIO and participant.identity.startswith("echo-"):
            incoming.put_nowait(track)

    source = rtc.AudioSource(48000, 1, queue_size_ms=100)
    stream: rtc.AudioStream | None = None
    sender: asyncio.Task[None] | None = None
    try:
        async with asyncio.timeout(12), echo_room(settings, name):
            await caller.connect(url, token)
            track = rtc.LocalAudioTrack.create_audio_track("440-hz", source)
            await caller.local_participant.publish_track(track)
            remote = await incoming.get()
            stream = rtc.AudioStream(remote, sample_rate=48000, num_channels=1)
            started = time.perf_counter()

            async def send() -> None:
                for i in range(500):
                    samples = np.arange(i * 480, (i + 1) * 480)
                    pcm = (12000 * np.sin(2 * np.pi * 440 * samples / 48000)).astype(np.int16)
                    await source.capture_frame(rtc.AudioFrame(pcm.tobytes(), 48000, 1, 480))
                    await asyncio.sleep(max(0, started + (i + 1) * 0.01 - time.perf_counter()))

            sender = asyncio.create_task(send())
            received = np.empty(0, dtype=np.float64)
            async for event in stream:
                received = np.concatenate(
                    (received, np.frombuffer(event.frame.data, dtype=np.int16))
                )
                if len(received) < 2400:
                    continue
                window, received = received[:2400], received[2400:]
                rms = float(np.sqrt(np.mean(window**2)))
                spectrum = np.abs(np.fft.rfft(window * np.hanning(len(window)))) ** 2
                # 50 ms window: bins are 20 Hz apart. Include the Hann window's neighbours.
                fraction = float(spectrum[21:24].sum() / max(spectrum.sum(), 1))
                if rms > 500 and fraction > 0.8:
                    elapsed = 1000 * (time.perf_counter() - started)
                    print(
                        f"440 Hz audio round trip: {elapsed:.1f} ms "
                        f"(includes 50 ms analysis window); RMS={rms:.0f}, energy={fraction:.1%}"
                    )
                    assert elapsed < 5000
                    break
            else:
                pytest.fail("echo audio ended without returning the 440 Hz tone")
    finally:
        if sender:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)
        if stream:
            await stream.aclose()
        await caller.disconnect()
        await source.aclose()
