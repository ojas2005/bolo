import asyncio
import io
import wave
from collections.abc import Iterator
from email.parser import BytesParser
from email.policy import default

import httpx
import pytest
from groq import AsyncGroq, InternalServerError

from bolo.pipeline.groq_stt import GroqWhisperStt
from bolo.pipeline.stages import Transcript, VadEvent


class ScriptedVad:
    event_lag_ms = 0.0

    def __init__(self, events: list[VadEvent | None]) -> None:
        self.events: Iterator[VadEvent | None] = iter(events)

    def push(self, frame: bytes) -> VadEvent | None:
        return next(self.events)


async def test_segments_preroll_wav_and_final_only() -> None:
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        message = BytesParser(policy=default).parsebytes(
            b"Content-Type: "
            + request.headers["content-type"].encode()
            + b"\r\n\r\n"
            + request.content
        )
        parts = {p.get_param("name", header="content-disposition"): p for p in message.iter_parts()}
        assert parts["model"].get_payload(decode=True) == b"whisper-large-v3-turbo"
        assert b"Amul Taaza" in parts["prompt"].get_payload(decode=True)
        with wave.open(io.BytesIO(parts["file"].get_payload(decode=True)), "rb") as wav:
            assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
            seen.append(wav.readframes(wav.getnframes()))
        return httpx.Response(200, json={"text": f"utterance {len(seen)}"})

    async with AsyncGroq(
        api_key="test", http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    ) as client:
        stt = GroqWhisperStt(
            client,
            ScriptedVad(
                [None, "speech_start", None, "speech_end", None, "speech_start", "speech_end"]
            ),
        )
        frames = [bytes([i]) * 640 for i in range(7)]
        for frame in frames:
            await stt.send(frame)
        await stt.close()
        await stt.close()
        assert [t async for t in stt.results()] == [
            Transcript("utterance 1", True),
            Transcript("utterance 2", True),
        ]
        assert seen == [b"".join(frames[:4]), b"".join(frames[4:])]


async def test_provider_error_propagates_and_silence_is_not_transcribed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": "unavailable"}})

    async with AsyncGroq(
        api_key="test",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    ) as client:
        silent = GroqWhisperStt(client, ScriptedVad([None]))
        await silent.send(bytes(640))
        await silent.close()
        assert [t async for t in silent.results()] == []
        stt = GroqWhisperStt(client, ScriptedVad(["speech_start"]))
        await stt.send(bytes(640))
        await stt.close()  # flush speech even without a trailing VAD end
        with pytest.raises(InternalServerError):
            _ = [t async for t in stt.results()]


async def test_transcription_does_not_block_incoming_audio() -> None:
    started, release = asyncio.Event(), asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        started.set()
        await release.wait()
        return httpx.Response(200, json={"text": "bas"})

    async with AsyncGroq(
        api_key="test", http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    ) as client:
        stt = GroqWhisperStt(client, ScriptedVad(["speech_start", "speech_end", None]))
        await stt.send(bytes(640))
        await stt.send(bytes(640))
        results = stt.results()
        task = asyncio.create_task(anext(results))
        await asyncio.wait_for(started.wait(), 1)
        await asyncio.wait_for(stt.send(bytes(640)), 0.1)
        release.set()
        assert await task == Transcript("bas", True)
        await stt.close()
        assert [t async for t in results] == []
