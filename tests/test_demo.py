import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from bolo import demo
from bolo.config import Settings
from bolo.dialogue.tools import HttpShopClient
from bolo.observability.sink import HttpTraceSink
from bolo.pipeline.stages import Transcript


class Stt:
    def __init__(self, client):
        self.queue = asyncio.Queue()

    async def send(self, frame):
        if frame == b"end":
            await self.queue.put(Transcript("do packet Amul Taaza", True))

    async def close(self):
        await self.queue.put(None)

    async def results(self):
        while (item := await self.queue.get()) is not None:
            yield item


class Vad:
    event_lag_ms = 0

    def push(self, frame):
        return "speech_start" if frame == b"start" else "speech_end"


class Output:
    def __init__(self, room):
        self.chunks = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def play(self, chunk):
        self.chunks.append(chunk)

    async def clear(self):
        pass


class Tts:
    async def synthesize(self, text):
        yield bytes(640)


class Llm:
    async def warm(self):
        pass

    async def stream(self, system, history, tools):
        assert "Bolo Kirana" in system
        assert history[-1]["content"].startswith("[order:")
        assert tools.session._caller_turns == 1
        _, error = await tools.run("search_catalog", {"query": "Amul Taaza"})
        assert not error
        yield "Theek hai. Aur kuch?"


@pytest.mark.parametrize(("denoise", "phone_path"), [(False, False), (True, False), (False, True)])
async def test_call_uses_tools_http_sink_and_record(monkeypatch, caplog, denoise, phone_path):
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.path == "/products/search":
            return httpx.Response(200, json={"quantity": None, "results": []})
        return httpx.Response(204)

    def client():
        return httpx.AsyncClient(base_url="http://shop", transport=httpx.MockTransport(handler))

    monkeypatch.setattr(
        demo, "HttpShopClient", lambda url, token: HttpShopClient(url, token, client())
    )
    monkeypatch.setattr(
        demo, "HttpTraceSink", lambda url, token: HttpTraceSink(url, token, client())
    )
    monkeypatch.setattr(demo, "GroqWhisperStt", Stt)
    monkeypatch.setattr(demo, "SileroVad", Vad)
    monkeypatch.setattr(demo, "LiveKitAudioOut", Output)
    processed = []

    class Denoiser:
        def __init__(self):
            assert denoise or phone_path

        def process(self, frame):
            processed.append(frame)
            return frame.removeprefix(b"noisy-")

    monkeypatch.setattr(demo, "Denoiser", Denoiser)

    async def frames(room, identity):
        assert identity == "caller"
        yield b"noisy-start" if denoise or phone_path else b"start"
        yield b"noisy-end" if denoise or phone_path else b"end"

    monkeypatch.setattr(demo, "caller_frames", frames)
    settings = Settings(
        _env_file=None, groq_api_key="test", shop_api_token="shop-token", noise_suppression=denoise
    )
    with caplog.at_level("INFO"):
        await demo._call(
            settings,
            object(),
            "caller",
            Llm(),
            Tts(),
            None,
            "9999999999",
            "Bolo Kirana",
            phone_path=phone_path,
        )
    import json

    assert [r.url.path for r in requests] == ["/products/search", "/traces", "/calls"]
    assert all(r.headers["authorization"] == "Bearer shop-token" for r in requests)
    trace, call = [json.loads(r.content) for r in requests[-2:]]
    assert trace["call_id"] == call["call_id"]
    assert "playout_start" in trace["marks"]
    assert call["notice_played"] is True
    assert call["transcript"][-2:] == [
        {"role": "user", "content": "do packet Amul Taaza"},
        {"role": "assistant", "content": "Theek hai. Aur kuch?"},
    ]
    assert "caller: do packet" in caplog.text and "agent: Theek hai" in caplog.text
    assert processed == ([b"noisy-start", b"noisy-end"] if denoise or phone_path else [])


async def test_room_cancels_departed_caller_and_serves_next(monkeypatch):
    class Room:
        def __init__(self):
            self.handlers = {}

        def on(self, name):
            def register(fn):
                self.handlers[name] = fn
                return fn

            return register

        connect = AsyncMock()
        disconnect = AsyncMock()

    llm = SimpleNamespace(aclose=AsyncMock())
    monkeypatch.setattr(demo.rtc, "Room", Room)
    monkeypatch.setattr(demo.GroqProvider, "from_key", lambda *args, **kwargs: llm)
    monkeypatch.setattr(demo, "room_token", lambda *args: ("ws://fake", "fake"))
    monkeypatch.setattr(demo, "warm_up", AsyncMock(return_value=None))
    started, saved = [], []
    ready = asyncio.Event()

    async def call(settings, room, identity, *args):
        started.append(identity)
        ready.set()
        try:
            await asyncio.Event().wait()
        finally:
            saved.append(identity)

    monkeypatch.setattr(demo, "_call", call)
    settings = Settings(_env_file=None, groq_api_key="test", shop_api_token="test")
    async with demo.demo_room(settings, "demo") as room:
        for identity in ("first", "second"):
            ready.clear()
            participant = SimpleNamespace(identity=identity)
            room.handlers["track_subscribed"](
                SimpleNamespace(kind=demo.rtc.TrackKind.KIND_AUDIO), None, participant
            )
            await asyncio.wait_for(ready.wait(), 1)
            room.handlers["participant_disconnected"](participant)
            await asyncio.sleep(0)
            await asyncio.sleep(0)
    assert started == saved == ["first", "second"]
    llm.aclose.assert_awaited_once()


async def test_hangup_records_call_and_closes_clients(monkeypatch):
    from unittest.mock import Mock

    import pytest

    started = asyncio.Event()
    shop = Mock(record_call=AsyncMock(), aclose=AsyncMock())
    sink = Mock(aclose=AsyncMock())
    monkeypatch.setattr(demo, "HttpShopClient", lambda *args: shop)
    monkeypatch.setattr(demo, "HttpTraceSink", lambda *args: sink)
    monkeypatch.setattr(demo, "LiveKitAudioOut", Output)
    monkeypatch.setattr(demo, "SileroVad", Vad)
    monkeypatch.setattr(demo, "GroqWhisperStt", Stt)

    async def frames(room, identity):
        started.set()
        await asyncio.Event().wait()
        yield b"end"

    monkeypatch.setattr(demo, "caller_frames", frames)
    settings = Settings(_env_file=None, groq_api_key="test", shop_api_token="test")
    task = asyncio.create_task(
        demo._call(settings, object(), "caller", Llm(), Tts(), None, "9999999999", "Bolo Kirana")
    )
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    shop.record_call.assert_awaited_once()
    shop.aclose.assert_awaited_once()
    sink.aclose.assert_awaited_once()


async def test_full_order_and_empty_reply_fallback(monkeypatch):
    import json

    turn_done = asyncio.Event()
    requests = []

    def handler(request):
        requests.append(request)
        path = request.url.path
        if path == "/products/search":
            return httpx.Response(200, json={"quantity": None, "results": []})
        if path == "/products/1":
            return httpx.Response(
                200,
                json={
                    "id": 1,
                    "name": "Amul Taaza",
                    "size": "500 ml",
                    "price_paise": 2700,
                    "in_stock": True,
                },
            )
        if path == "/orders":
            return httpx.Response(201, json={"id": 42})
        if path == "/traces":
            turn_done.set()
        return httpx.Response(204)

    def client():
        return httpx.AsyncClient(base_url="http://shop", transport=httpx.MockTransport(handler))

    class OrderLlm(Llm):
        async def stream(self, system, history, tools):
            turn = tools.session._caller_turns
            calls = {
                1: [
                    ("search_catalog", {"query": "Amul Taaza"}),
                    ("add_item", {"product_id": 1, "qty": 2}),
                ],
                2: [("start_read_back", {})],
                3: [("accept_read_back", {})],
                4: [
                    ("set_fulfilment", {"mode": "pickup", "payment": "cash"}),
                    ("confirm_order", {}),
                ],
                5: [],  # observed live: a model response with no text
            }
            for name, args in calls[turn]:
                _, error = await tools.run(name, args)
                assert not error
            if turn != 5:
                yield "Theek hai."

    async def frames(room, identity):
        for _ in range(5):
            turn_done.clear()
            yield b"start"
            yield b"end"
            await asyncio.wait_for(turn_done.wait(), 2)

    monkeypatch.setattr(
        demo, "HttpShopClient", lambda url, token: HttpShopClient(url, token, client())
    )
    monkeypatch.setattr(
        demo, "HttpTraceSink", lambda url, token: HttpTraceSink(url, token, client())
    )
    monkeypatch.setattr(demo, "GroqWhisperStt", Stt)
    monkeypatch.setattr(demo, "SileroVad", Vad)
    monkeypatch.setattr(demo, "LiveKitAudioOut", Output)
    monkeypatch.setattr(demo, "caller_frames", frames)
    settings = Settings(_env_file=None, groq_api_key="test", shop_api_token="test")
    await demo._call(
        settings, object(), "caller", OrderLlm(), Tts(), None, "9999999999", "Bolo Kirana"
    )
    orders = [json.loads(r.content) for r in requests if r.url.path == "/orders"]
    record = json.loads(requests[-1].content)
    assert len(orders) == 1
    assert orders[0]["items"] == [{"product_id": 1, "qty": 2}]
    assert orders[0]["fulfilment"] == "pickup" and orders[0]["payment"] == "cash"
    assert record["order_id"] == 42 and record["notice_played"] is True
    assert record["transcript"][-1]["content"] == "Maaf kijiye, ek baar phir boliye?"


async def test_sarvam_default_speaker_override_and_cleanup(monkeypatch):
    from bolo.pipeline.mac_tts import MacSayTts
    from bolo.pipeline.sarvam_tts import SarvamTts

    class Room:
        def on(self, name):
            return lambda fn: fn

        connect = AsyncMock()
        disconnect = AsyncMock()

    monkeypatch.setattr(demo.rtc, "Room", Room)
    monkeypatch.setattr(
        demo.GroqProvider, "from_key", lambda *args, **kwargs: SimpleNamespace(aclose=AsyncMock())
    )
    monkeypatch.setattr(demo, "room_token", lambda *args: ("ws://fake", "fake"))
    warm = AsyncMock(return_value=None)
    monkeypatch.setattr(demo, "warm_up", warm)
    settings = Settings(
        _env_file=None,
        groq_api_key="test",
        shop_api_token="test",
        sarvam_api_key="test",
    )
    async with demo.demo_room(settings, "demo", speaker="ritu_hi_customer"):
        tts = warm.call_args.args[1]
        assert isinstance(tts, SarvamTts)
        assert tts.speaker == "ritu_hi_customer"
    assert tts._closed
    async with demo.demo_room(settings, "demo", tts_provider="say", voice="Lekha"):
        tts = warm.call_args.args[1]
        assert isinstance(tts, MacSayTts)
        assert tts.voice == "Lekha"
