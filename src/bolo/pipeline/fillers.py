"""Acknowledgements synthesised once at call start, then rotated during slow replies."""

from collections.abc import Sequence
from itertools import cycle

from bolo.pipeline.stages import Tts

APOLOGY = "Maaf kijiye, line mein thodi dikkat hai. Shopkeeper aapko thodi der mein call karenge."

DEFAULT_FILLERS = ("Haan ji.", "Ek second.", "Achha.", "Dekhta hoon.")


class FillerCache:
    def __init__(self, clips: Sequence[tuple[bytes, ...]], apology: tuple[bytes, ...] = ()) -> None:
        # An empty rotation would raise StopIteration mid-reply and end the call.
        if not clips:
            raise ValueError("FillerCache needs at least one clip")
        self._clips = cycle(clips)
        self.apology = apology

    @classmethod
    async def build(cls, tts: Tts, texts: Sequence[str] = DEFAULT_FILLERS) -> "FillerCache":
        clips = []
        for text in texts:
            clips.append(tuple([chunk async for chunk in tts.synthesize(text)]))
        return cls(clips)

    def next(self) -> tuple[bytes, ...]:
        return next(self._clips)
