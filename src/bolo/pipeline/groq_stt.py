"""Utterance-based Whisper adapter for the local demo; no interim transcripts."""

import asyncio
import io
import wave
from collections import deque
from collections.abc import AsyncIterator

from groq import AsyncGroq

from bolo.pipeline.stages import Transcript, Vad
from bolo.pipeline.vad import SileroVad

# Whisper spells unseen words phonetically ("chahiye" came out "chaayye", which the model
# took for chai), so list the words every order uses.
PROMPT = (
    "Romanised Hinglish kirana order: do packet Amul Taaza doodh chahiye, ek kilo Aashirvaad"
    " atta, aur kuch nahi, bas itna hi, haan ji sahi hai, pickup karunga, cash dunga."
)


class GroqWhisperStt:
    """Own the segmenter's VAD; the caller owns the reusable Groq client.

    Recognition runs in results(), independently of send(), so an HTTP request never
    blocks incoming VAD/barge-in. Bound pending utterances and fail on overload.
    """

    def __init__(self, client: AsyncGroq, vad: Vad | None = None) -> None:
        self._client = client
        self._vad = vad if vad is not None else SileroVad(min_silence_ms=400)
        self._before: deque[bytes] = deque(maxlen=15)  # 300 ms, including VAD onset lag
        self._speech: bytearray | None = None
        self._utterances: asyncio.Queue[bytes | None] = asyncio.Queue(8)
        self._closed = False

    async def send(self, frame: bytes) -> None:
        if self._closed:
            raise RuntimeError("STT is closed")
        if len(frame) != 640:
            raise ValueError("expected 20 ms of 16 kHz mono 16-bit PCM")
        event = self._vad.push(frame)
        if self._speech is None:
            self._before.append(frame)
            if event == "speech_start":
                self._speech = bytearray(b"".join(self._before))
                self._before.clear()
        else:
            self._speech.extend(frame)
            if len(self._speech) > 60 * 32000:
                raise ValueError("Whisper utterance exceeded 60 seconds")
            if event == "speech_end":
                self._utterances.put_nowait(bytes(self._speech))
                self._speech = None

    async def results(self) -> AsyncIterator[Transcript]:
        while (pcm := await self._utterances.get()) is not None:
            wav = io.BytesIO()
            with wave.open(wav, "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(16000)
                out.writeframes(pcm)
            result = await self._client.audio.transcriptions.create(
                file=("utterance.wav", wav.getvalue(), "audio/wav"),
                model="whisper-large-v3-turbo",
                prompt=PROMPT,
                response_format="json",
                temperature=0,
            )
            yield Transcript(result.text.strip(), final=True)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._speech:
            self._utterances.put_nowait(bytes(self._speech))
            self._speech = None
        self._utterances.put_nowait(None)
