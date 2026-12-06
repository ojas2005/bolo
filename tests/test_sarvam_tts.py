import asyncio
import base64
import math
import struct
import time
from contextlib import aclosing
from types import SimpleNamespace

import aiohttp
import pytest

from bolo.config import Settings
from bolo.pipeline.orchestrator import Conversation
from bolo.pipeline.sarvam_tts import SarvamTts
from tests.test_orchestrator import FakeLlm, FakeStt, ScriptedVad, frames


def pcm(values):
    return struct.pack(f"<{len(values)}h", *values)


def audio(data):
    return {
        "type": "audio",
        "data": {"audio": base64.b64encode(data).decode(), "content_type": "audio/pcm"},
    }


FINAL = {"type": "event", "data": {"event_type": "final"}}


class FakeSocket:
    def __init__(self, server):
        self.server = server
        self.closed = False
        self.incoming = asyncio.Queue()
        self.sent = []
        self.tasks = []
        self.text = ""
        self.pinged = asyncio.Event()

    async def send_json(self, message):
        if self.closed:
            raise ConnectionError("closed")
        self.sent.append(message)
        if message["type"] == "ping":
            self.pinged.set()
        if message["type"] == "text":
            self.text = message["data"]["text"]
        if message["type"] == "flush":
            self.tasks.append(asyncio.create_task(self.server.reply(self, self.text)))

    def __aiter__(self):
        return self

    async def __anext__(self):
        message = await self.incoming.get()
        if message is None:
            raise StopAsyncIteration
        return SimpleNamespace(type=aiohttp.WSMsgType.TEXT, json=lambda: message)

    async def close(self):
        self.closed = True
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        await self.incoming.put(None)


class FakeServer:
    def __init__(self):
        self.sockets = []
        self.responses = []
        self.delay = 0
        self.burst_delay = 0
        self.requests = []
        self.session_closed = False
        self.connected = asyncio.Event()

    async def ws_connect(self, url, **kwargs):
        self.requests.append((url, kwargs))
        ws = FakeSocket(self)
        self.sockets.append(ws)
        self.connected.set()
        return ws

    async def close(self):
        self.session_closed = True

    async def reply(self, ws, text):
        response = self.responses.pop(0) if self.responses else [audio(bytes(1280)), FINAL]
        await asyncio.sleep(self.delay)
        for index, message in enumerate(response):
            if index and message["type"] == "audio":
                await asyncio.sleep(self.burst_delay)
            await ws.incoming.put(message)


@pytest.fixture
async def transport(monkeypatch):
    server = FakeServer()
    monkeypatch.setattr(aiohttp, "ClientSession", lambda **kwargs: server)
    yield server
    for ws in server.sockets:
        await ws.close()


def client(**kwargs):
    return SarvamTts(Settings(_env_file=None, sarvam_api_key="test-key"), **kwargs)


async def collect(tts, text="Haan ji."):
    return b"".join([chunk async for chunk in tts.synthesize(text)])


async def test_config_auth_and_reuse_across_phrases(transport):
    async with aclosing(client()) as tts:
        for _ in range(3):
            assert len(await collect(tts)) == 1280
        assert len(transport.sockets) == 1
        sent = transport.sockets[0].sent
        assert [m["type"] for m in sent] == ["config", "text", "flush"] + ["text", "flush"] * 2
        assert sent[0]["data"] == {
            "language_code": "hi-IN",
            "speaker": tts.speaker,
            "speech_sample_rate": 16000,
            "output_audio_codec": "linear16",
            "min_buffer_size": 30,
        }
        url, args = transport.requests[0]
        assert "model=bulbul:v4-flash&send_completion_event=true" in url
        assert "test-key" not in url
        assert args["headers"] == {"Api-Subscription-Key": "test-key"}
    assert transport.session_closed
    assert all(ws.closed for ws in transport.sockets)


async def test_rechunk_keeps_half_samples_and_only_pads_final_frame(transport):
    raw = pcm([0] * 80 + list(range(1200)) + [0] * 80)
    cuts = [0, 1, 7, 644, 645, 1955, len(raw)]
    transport.responses = [
        [audio(raw[a:b]) for a, b in zip(cuts, cuts[1:], strict=False)] + [FINAL]
    ]
    async with aclosing(client()) as tts:
        chunks = [c async for c in tts.synthesize("test")]
    assert all(len(c) == 640 for c in chunks)
    assert b"".join(chunks) == raw.ljust(math.ceil(len(raw) / 640) * 640, b"\0")


@pytest.mark.parametrize("count", [1, 79, 320, 321, 350, 400, 640, 1000])
async def test_nonzero_edges_fade_even_across_frame_boundary(transport, count):
    transport.responses = [[audio(pcm([12000] * count)), FINAL]]
    async with aclosing(client()) as tts:
        result = await collect(tts)
    samples = struct.unpack(f"<{len(result) // 2}h", result)
    assert samples[0] == samples[count - 1] == 0
    assert max(abs(b - a) for a, b in zip(samples, samples[1:], strict=False)) <= 156
    assert all(s == 0 for s in samples[count:])


async def test_idle_ping_and_remote_close_reconnect(transport):
    async with aclosing(client(ping_interval=0.01)) as tts:
        await collect(tts)
        old = transport.sockets[0]
        async with asyncio.timeout(1):
            await old.pinged.wait()
        await old.close()
        await collect(tts)
        assert len(transport.sockets) == 2
        assert transport.sockets[1].sent[0]["type"] == "config"


async def test_early_close_discards_queued_old_audio(transport):
    transport.responses = [
        [audio(pcm([4000] * 3200)), audio(pcm([8000] * 3200)), FINAL],
        [audio(pcm([0] * 80 + [2000] * 480 + [0] * 80)), FINAL],
    ]
    async with aclosing(client()) as tts:
        stream = tts.synthesize("old")
        await anext(stream)
        await stream.aclose()
        assert transport.sockets[0].closed
        assert await collect(tts, "new") == pcm([0] * 80 + [2000] * 480 + [0] * 80)
        assert len(transport.sockets) == 2


async def test_cancellation_while_waiting_for_audio_closes_socket(transport):
    transport.delay = 10
    async with aclosing(client()) as tts:
        stream = tts.synthesize("cancel")
        task = asyncio.create_task(anext(stream))
        async with asyncio.timeout(1):
            await transport.connected.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert transport.sockets[0].closed
        transport.delay = 0
        assert await collect(tts)
        assert len(transport.sockets) == 2


@pytest.mark.parametrize(
    "messages,match",
    [
        ([{"type": "error", "data": {"code": 422, "message": "bad voice"}}], "422: bad voice"),
        ([audio(b"\x00"), FINAL], "incomplete PCM sample"),
    ],
)
async def test_errors_raise_and_discard_socket(transport, messages, match):
    transport.responses = [messages]
    async with aclosing(client()) as tts:
        with pytest.raises((RuntimeError, ValueError), match=match):
            await collect(tts)
        assert transport.sockets[0].closed
        assert await collect(tts)


async def test_timeout_and_mid_phrase_remote_close_raise(transport):
    async with aclosing(client(receive_timeout=0.02)) as tts:
        transport.responses = [[]]
        with pytest.raises(TimeoutError):
            await collect(tts)
        transport.responses = [[]]
        transport.connected.clear()
        task = asyncio.create_task(collect(tts))
        async with asyncio.timeout(1):
            await transport.connected.wait()
        await transport.sockets[-1].close()
        with pytest.raises(RuntimeError, match="closed before phrase completion"):
            await task


async def test_empty_and_too_long_text_do_not_connect(transport):
    async with aclosing(client()) as tts:
        assert await collect(tts, " ") == b""
        with pytest.raises(ValueError, match="2500"):
            await collect(tts, "a" * 2501)
    assert not transport.sockets


class RealtimeOut:
    """A separate 20 ms device clock, with just one frame of transport buffering."""

    def __init__(self):
        self.queue = asyncio.Queue(1)
        self.chunks = []
        self.underruns = 0
        self.started = asyncio.Event()
        self.queued = asyncio.Event()

    async def play(self, chunk):
        assert len(chunk) == 640
        await self.queue.put(chunk)
        self.queued.set()

    async def clear(self):
        while not self.queue.empty():
            self.queue.get_nowait()

    async def consume(self):
        chunk = await self.queue.get()  # startup latency is not an underrun
        self.started.set()
        deadline = time.monotonic()
        while chunk is not None:
            self.chunks.append(chunk)
            deadline += 0.02
            await asyncio.sleep(max(0, deadline - time.monotonic()))
            try:
                chunk = self.queue.get_nowait()
            except asyncio.QueueEmpty:
                self.underruns += 1
                chunk = bytes(640)

    async def finish(self):
        await self.queue.put(None)


def conversation(tts, output):
    return Conversation(
        call_id="sarvam-test",
        system="test",
        llm=FakeLlm(["Do packet doodh. Total 54 rupaye. Theek hai?"], token_delay=0),
        vad=ScriptedVad(),
        stt=FakeStt(["do packet doodh"]),
        tts=tts,
        audio_out=output,
        notice=None,
        turn_detector=None,
        preempt_after=None,
    )


async def test_real_conversation_has_no_phrase_gaps_or_clicks(transport):
    # Each server message carries 1 s of PCM, produced faster than real time.
    # A 90 ms first response and 150 ms between bursts exercise queue backpressure.
    transport.delay, transport.burst_delay = 0.09, 0.15
    phrase = pcm([round(8000 * math.cos(i * 2 * math.pi / 160)) for i in range(32000)])
    transport.responses = [[audio(phrase[:32000]), audio(phrase[32000:]), FINAL] for _ in range(3)]
    output = RealtimeOut()
    async with aclosing(client()) as tts, asyncio.TaskGroup() as tasks:
        tasks.create_task(output.consume())
        await conversation(tts, output).run(frames("SSS..."))
        await output.finish()
    assert len(output.chunks) == 300
    assert output.underruns == 0
    samples = struct.unpack("<96000h", b"".join(output.chunks))
    for boundary in (32000, 64000):
        assert samples[boundary - 1] == samples[boundary] == 0
        assert (
            max(abs(samples[i + 1] - samples[i]) for i in range(boundary - 80, boundary + 80)) < 400
        )
    assert len(transport.sockets) == 1


async def test_conversation_cancellation_on_full_audio_queue_closes_generator(transport):
    transport.responses = [[audio(pcm([1000] * 64000)), FINAL]]
    output = RealtimeOut()
    async with aclosing(client()) as tts:
        task = asyncio.create_task(conversation(tts, output).run(frames("SSS...")))
        async with asyncio.timeout(1):
            await output.queued.wait()
        await asyncio.sleep(0.01)  # producer is now blocked on Conversation's full queue
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert transport.sockets[0].closed
        assert await collect(tts, "fresh") == bytes(1280)
        assert len(transport.sockets) == 2


async def test_concurrent_phrases_are_serialized(transport):
    async with aclosing(client()) as tts:
        first = tts.synthesize("first")
        await anext(first)
        next_phrase = asyncio.create_task(collect(tts, "second"))
        await asyncio.sleep(0)
        assert [m["data"]["text"] for m in transport.sockets[0].sent if m["type"] == "text"] == [
            "first"
        ]
        await first.aclose()
        assert await next_phrase
        assert len(transport.sockets) == 2
