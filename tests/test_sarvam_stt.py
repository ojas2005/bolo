import asyncio
import base64
import time
from collections.abc import AsyncIterator, Iterator

import pytest
from aiohttp import WSMsgType, web
from pydantic import SecretStr

from bolo.config import Settings
from bolo.pipeline.sarvam_stt import SarvamStt
from bolo.pipeline.stages import Transcript, VadEvent


class ScriptedVad:
    event_lag_ms = 0.0

    def __init__(self, events: list[VadEvent | None]) -> None:
        self.events: Iterator[VadEvent | None] = iter(events)

    def push(self, frame: bytes) -> VadEvent | None:
        return next(self.events, None)


class FakeSarvam:
    """A local Saaras realtime socket. Each connection numbers its utterances from zero."""

    def __init__(self) -> None:
        self.connections: list[list[dict[str, object]]] = []
        self.queries: list[dict[str, str]] = []
        self.drop_after_audio: dict[int, int] = {}  # connection -> close after N audio frames
        self.close_after_final: set[int] = set()
        self.reject_all = False
        self.send_finals = True

    async def handle(self, request: web.Request) -> web.WebSocketResponse:
        assert request.headers["Api-Subscription-Key"] == "k"
        assert request.query["endpointing"] == "manual"
        self.queries.append(dict(request.query))
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        number, seen = len(self.connections), []
        self.connections.append(seen)
        if self.reject_all:
            await ws.close()
            return ws
        index, audio = 0, 0
        async for message in ws:
            if message.type != WSMsgType.TEXT:
                break
            data = message.json()
            seen.append(data)
            if data["event"] == "audio_input":
                audio += 1
                if audio == self.drop_after_audio.get(number):
                    await ws.close()
                    break
                if audio == 2:
                    await ws.send_json({"event": "transcript.partial", "utterance_idx": index,
                                        "text": "दो पैकेट"})  # fmt: skip
            elif data["event"] == "flush" and self.send_finals:
                await ws.send_json({"event": "transcript.final", "utterance_idx": index,
                                    "text": f"do packet doodh {index}"})  # fmt: skip
                index += 1
                if number in self.close_after_final:
                    await ws.close()
                    break
            elif data["event"] == "end":
                break
        return ws


@pytest.fixture
async def server() -> AsyncIterator[tuple[FakeSarvam, str]]:
    fake = FakeSarvam()
    app = web.Application()
    app.router.add_get("/ws", fake.handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    yield fake, f"http://127.0.0.1:{port}/ws"
    await runner.cleanup()


def stt(url: str, vad: ScriptedVad, **kwargs: object) -> SarvamStt:
    settings = Settings(sarvam_api_key=SecretStr("k"))
    return SarvamStt(settings, vad, url=url, retry_delays=(0.01, 0.01), **kwargs)  # type: ignore[arg-type]


def frame(n: int) -> bytes:
    return bytes([n]) * 640


async def speak(s: SarvamStt, count: int, start: int = 0) -> None:
    for n in range(start, start + count):
        await s.send(frame(n))
        await asyncio.sleep(0.005)


async def collect(s: SarvamStt, finals: int) -> list[Transcript]:
    out: list[Transcript] = []

    async def run() -> None:
        async for t in s.results():
            out.append(t)
            if sum(x.final for x in out) == finals:
                return

    await asyncio.wait_for(run(), 3)
    return out


def audio_sent(events: list[dict[str, object]]) -> list[int]:
    return [base64.b64decode(str(e["audio"]))[0] for e in events if e["event"] == "audio_input"]


async def test_interim_then_final_with_preroll_and_manual_endpointing(server) -> None:  # type: ignore[no-untyped-def]
    fake, url = server
    # 3 quiet frames, speech starts on frame 3, ends on frame 6, then silence.
    s = stt(url, ScriptedVad([None, None, None, "speech_start", None, None, "speech_end"]))
    results = asyncio.create_task(collect(s, finals=1))
    await speak(s, 9)
    out = await results
    await s.close()

    assert out[0] == Transcript("दो पैकेट", final=False), "interim arrives before the final"
    assert out[-1] == Transcript("do packet doodh 0", final=True)
    events = fake.connections[0]
    kinds = [e["event"] for e in events if e["event"] != "audio_input"]
    assert kinds[:3] == ["speech_start", "speech_end", "flush"]
    assert audio_sent(events)[:7] == [0, 1, 2, 3, 4, 5, 6], "pre-roll and speech, in order"


async def test_a_socket_dropped_mid_utterance_replays_it_and_finalises_once(server) -> None:  # type: ignore[no-untyped-def]
    fake, url = server
    fake.drop_after_audio[0] = 3  # the first socket dies mid-utterance
    s = stt(url, ScriptedVad([None, "speech_start", None, None, None, "speech_end"]))
    results = asyncio.create_task(collect(s, finals=1))
    await speak(s, 8)
    out = await results
    await s.close()

    assert [t for t in out if t.final] == [Transcript("do packet doodh 0", final=True)]
    assert len(fake.connections) == 2
    assert audio_sent(fake.connections[1])[:6] == [0, 1, 2, 3, 4, 5], "replayed from pre-roll"


async def test_a_drop_between_utterances_loses_nothing(server) -> None:  # type: ignore[no-untyped-def]
    fake, url = server
    fake.close_after_final.add(0)
    vad = ScriptedVad(["speech_start", None, "speech_end", None, None, None,
                       "speech_start", None, "speech_end"])  # fmt: skip
    s = stt(url, vad)
    results = asyncio.create_task(collect(s, finals=2))
    await speak(s, 3)
    await asyncio.sleep(0.2)  # first final arrives, then the socket closes
    await speak(s, 7, start=3)
    out = await results
    await s.close()

    # Utterance indices restart on the new socket; each utterance finalises exactly once.
    assert [t.text for t in out if t.final] == ["do packet doodh 0", "do packet doodh 0"]
    assert len(fake.connections) == 2


async def test_gives_up_after_repeated_failures(server) -> None:  # type: ignore[no-untyped-def]
    fake, url = server
    fake.reject_all = True
    s = stt(url, ScriptedVad(["speech_start", None, "speech_end"]))
    await speak(s, 3)
    with pytest.raises(RuntimeError, match="reconnect attempts"):
        await collect(s, finals=1)
    with pytest.raises(RuntimeError):
        await s.send(frame(9))  # the failure also surfaces on the audio path
    assert len(fake.connections) == 3  # first try plus two retries


async def test_keeps_an_idle_socket_alive_with_silence_and_ping(server) -> None:  # type: ignore[no-untyped-def]
    fake, url = server
    s = stt(url, ScriptedVad([]), keepalive_interval=0.05)
    await s.send(frame(1))  # no speech: only opens the socket
    await asyncio.sleep(0.3)
    await s.close()
    events = fake.connections[0]
    assert any(e["event"] == "ping" for e in events)
    assert 0 in audio_sent(events), "silence counts as audio for the 60 s idle limit"


async def test_close_does_not_wait_forever_for_a_final(server) -> None:  # type: ignore[no-untyped-def]
    fake, url = server
    fake.send_finals = False
    s = stt(url, ScriptedVad(["speech_start", None, "speech_end"]), close_timeout=0.2)
    await speak(s, 3)
    started = time.monotonic()
    await s.close()
    assert time.monotonic() - started < 1


def test_catalog_keyterms_rank_brands_and_respect_sarvam_limits() -> None:
    from bolo.pipeline.sarvam_stt import MAX_KEYTERMS, catalog_keyterms

    products = [
        {"name": "Amul Taaza Milk", "brand": "Amul"},
        {"name": "Amul Butter", "brand": "Amul"},
        {"name": "Parle-G Biscuits", "brand": "Parle"},  # callers say "Parle-G"
        {"name": "Tide Detergent", "brand": "Tide"},
        {"name": "Surf Excel Easy Wash", "brand": "Surf Excel"},
        {"name": "Eggs", "brand": None},  # unbranded: nothing to bias
    ]
    assert catalog_keyterms(products) == ["Amul", "Surf Excel", "Parle-G", "Tide"]
    many = [{"name": f"Brand{i:02d} Item", "brand": f"Brand{i:02d}"} for i in range(60)]
    many.append({"name": "X Item", "brand": "X" * 65})  # over 64 chars: never sent
    terms = catalog_keyterms(many)
    assert len(terms) == MAX_KEYTERMS and all(len(t) <= 64 for t in terms)


async def test_keyterms_are_sent_as_a_json_array(server) -> None:  # type: ignore[no-untyped-def]
    import json

    fake, url = server
    s = stt(url, ScriptedVad([]), keyterms=["Parle-G", "Amul"])
    await s.send(frame(1))
    await asyncio.sleep(0.2)
    await s.close()
    assert json.loads(fake.queries[0]["keyterms"]) == ["Parle-G", "Amul"]


def test_out_of_range_keyterms_are_refused_before_connecting() -> None:
    settings = Settings(sarvam_api_key=SecretStr("k"))
    for bad in (["x"] * 51, ["y" * 65], [" "]):
        with pytest.raises(ValueError, match="keyterms"):
            SarvamStt(settings, keyterms=bad)
