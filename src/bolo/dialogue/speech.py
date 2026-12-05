"""Last-mile cleanup of a phrase before text-to-speech.

The prompt asks for speakable text, but TTS must never read "Rs. 354" or "₹54.50" aloud as
symbols, so amounts and units are rewritten deterministically here as well.
"""

import re

_AMOUNT = re.compile(
    r"(?:₹|\bRs\.?|\bINR)\s*(\d+(?:,\d{2,3})*)(?:\.(\d{1,2}))?(?:\s*/-)?", re.IGNORECASE
)
_UNITS = {
    "kg": "kilo", "kgs": "kilo", "g": "gram", "gm": "gram", "gms": "gram",
    "ltr": "litre", "l": "litre", "pcs": "piece", "pc": "piece", "pkt": "packet",
}  # fmt: skip
_UNIT = re.compile(r"\b(\d+(?:\.\d+)?)\s*(" + "|".join(_UNITS) + r")\b", re.IGNORECASE)


def _amount(m: re.Match[str]) -> str:
    rupees = m.group(1).replace(",", "")
    paise = (m.group(2) or "").ljust(2, "0")
    if paise and int(paise):
        return f"{rupees} rupaye {int(paise)} paise"
    return f"{rupees} rupaye"


def speakable(phrase: str) -> str:
    phrase = _AMOUNT.sub(_amount, phrase)
    phrase = _UNIT.sub(lambda m: f"{m.group(1)} {_UNITS[m.group(2).lower()]}", phrase)
    return phrase


def amount_issues(text: str) -> list[str]:
    """Money written in a way the prompt forbids (Rs, ₹, INR, decimals). Used by the eval."""
    return [m.group(0) for m in _AMOUNT.finditer(text)] + re.findall(
        r"\b\d+\.\d+\s*rupa", text, flags=re.IGNORECASE
    )
