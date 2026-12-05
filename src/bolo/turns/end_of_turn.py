"""A pluggable turn detector, with a small Hinglish fallback for ordering calls."""

import unicodedata
from collections.abc import Sequence
from typing import Protocol

from bolo.llm.base import ChatTurn

_HANGING = {
    # Connectors and possessives.
    "aur", "ya", "phir", "toh", "ki", "ka", "ke", "wala", "wali", "matlab",
    "and", "or", "with", "then",
    "और", "या", "फिर", "तो", "कि", "का", "के", "की", "वाला", "वाली", "मतलब",
    # Common quantities. Not "do"/"दो": at the end of an order it almost always means
    # "give" ("bhej do", "kar do"), and "do packet" still waits on "packet".
    "ek", "teen", "char", "paanch", "aadha", "one", "two", "three", "half",
    "एक", "तीन", "चार", "पांच", "पाँच", "आधा",
    # Units and packs.
    "kilo", "gram", "litre", "liter", "packet", "pack", "darjan", "dozen",
    "किलो", "ग्राम", "लीटर", "पैकेट", "पैक", "दर्जन",
}  # fmt: skip
_CLOSERS = ("bas", "itna hi", "theek hai", "बस", "इतना ही", "ठीक है")


class TurnDetector(Protocol):
    async def end_probability(self, history: Sequence[ChatTurn], text: str) -> float:
        """Return the probability (0..1) that the caller has finished their turn."""
        ...


class HinglishTurnDetector:
    async def end_probability(self, history: Sequence[ChatTurn], text: str) -> float:
        # Remove punctuation, not vowel signs or other Devanagari combining marks.
        normalized = " ".join(
            "".join(
                " " if unicodedata.category(c).startswith("P") else c for c in text.lower()
            ).split()
        )
        ending = text.rstrip().rstrip("\"'”’»").rstrip()
        if ending.endswith(("?", "？")):
            return 0.9
        if ending.endswith((",", "，", "،")):
            return 0.1
        if any(normalized == c or normalized.endswith(" " + c) for c in _CLOSERS):
            return 0.9
        words = normalized.split()
        if not words or words[-1] in _HANGING or words[-1].isnumeric():
            return 0.1
        return 0.9
