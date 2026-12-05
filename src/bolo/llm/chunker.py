"""Cut a streamed LLM reply into speakable phrases for TTS."""

import re
from collections.abc import AsyncGenerator, AsyncIterable

# A clause ends at । . , ? ! only when whitespace follows, so "354.50" or "3.5kg" never split,
# and never at the dot of "Rs." so an amount stays in one phrase for speech cleanup.
_BOUNDARY = re.compile(r"(?<!\b[Rr]s)[।.,?!](?=\s)")


class PhraseChunker:
    def __init__(self, first_max_words: int = 8, max_words: int = 12) -> None:
        self._limits = (first_max_words, max_words)
        self._buf = ""
        self._first = True

    def feed(self, text: str) -> list[str]:
        self._buf += text
        out: list[str] = []
        while (phrase := self._next()) is not None:
            if _speakable(phrase):
                out.append(phrase)
                self._first = False
        return out

    def flush(self) -> str | None:
        tail, self._buf = self._buf.strip(), ""
        return tail if _speakable(tail) else None

    def _next(self) -> str | None:
        limit = self._limits[0] if self._first else self._limits[1]
        m = _BOUNDARY.search(self._buf)
        if m and len(self._buf[: m.end()].split()) <= limit:
            cut = m.end()
        else:
            # No clause end within the limit: cut after `limit` complete words.
            w = re.match(rf"\s*(?:\S+\s+){{{limit}}}", self._buf)
            if not w:
                return None
            cut = w.end()
        phrase, self._buf = self._buf[:cut].strip(), self._buf[cut:]
        return phrase


def _speakable(s: str) -> bool:
    return any(c.isalnum() for c in s)


async def phrases(tokens: AsyncIterable[str], **limits: int) -> AsyncGenerator[str]:
    chunker = PhraseChunker(**limits)
    async for t in tokens:
        for p in chunker.feed(t):
            yield p
    if tail := chunker.flush():
        yield tail
