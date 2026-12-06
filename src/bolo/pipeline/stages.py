"""Interfaces for the pipeline's provider stages. Real implementations arrive with BL-07
(audio I/O), BL-08 (Silero VAD), BL-09 (streaming STT) and BL-12 (streaming TTS).

Audio is 16 kHz mono 16-bit PCM in 20 ms frames (640 bytes) on the way in; TTS chunks
are whatever the provider streams, in the format the audio output expects.
"""

from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass
from typing import Literal, Protocol

from bolo.observability.trace import TurnTrace

VadEvent = Literal["speech_start", "speech_end"]


@dataclass(frozen=True)
class Transcript:
    text: str
    final: bool


class Vad(Protocol):
    # How long before the returned event it really happened: a VAD only reports speech_end
    # after its minimum silence, and latency traces must count from when the caller stopped.
    event_lag_ms: float

    def push(self, frame: bytes) -> VadEvent | None:
        """Feed one 20 ms frame; returns an event when speech starts or stops."""
        ...


class SttStream(Protocol):
    """One streaming recognition session for the whole call."""

    async def send(self, frame: bytes) -> None: ...

    def results(self) -> AsyncIterator[Transcript]:
        """Interim and final transcripts; ends after close()."""
        ...

    async def close(self) -> None: ...


class Tts(Protocol):
    def synthesize(self, text: str) -> AsyncGenerator[bytes]:
        """Audio chunks for one phrase. Close the generator on early exit."""
        ...


class AudioOut(Protocol):
    async def play(self, chunk: bytes) -> None:
        """Queue a chunk for the caller. Blocks when the jitter buffer is full, which is
        how a slow outbound path pushes back on TTS and the LLM."""
        ...

    async def clear(self) -> None:
        """Barge-in: stop at once and drop any audio still buffered for the caller."""
        ...


class TraceSink(Protocol):
    async def record(self, trace: TurnTrace) -> None: ...
