"""Acknowledgements synthesised once at call start, then rotated during slow replies."""

from collections.abc import Sequence
from itertools import cycle

from bolo.pipeline.stages import Tts

DEFAULT_FILLERS = ("Haan ji.", "Ek second.", "Achha.", "Dekhta hoon.")


class FillerCache:
    def __init__(self, clips: Sequence[tuple[bytes, ...]]) -> None:
        self._clips = cycle(clips)

    @classmethod
    async def build(cls, tts: Tts, texts: Sequence[str] = DEFAULT_FILLERS) -> "FillerCache":
        clips = []
        for text in texts:
            clips.append(tuple([chunk async for chunk in tts.synthesize(text)]))
        return cls(clips)

    def next(self) -> tuple[bytes, ...]:
        return next(self._clips)
