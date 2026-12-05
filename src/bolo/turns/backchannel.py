"""Tell a backchannel ("haan", "achha", "hmm", "ji") from a real interruption."""

import re
import unicodedata

# Spellings after collapsing repeated letters, so "haaan", "achhaa" and "hmmm" all match.
_BACKCHANNELS = {
    "ha", "han", "hanji", "haji", "acha", "achcha", "hm", "m", "mhm", "ji", "je",
    "ok", "okay", "thek", "thik", "hai", "sahi", "bilkul", "right", "yes", "yeah",
    "हा", "हाँ", "हां", "जी", "अच्छा", "हम", "हम्म", "ठीक", "है", "ओके",
}  # fmt: skip
_MAX_WORDS = 4  # "haan haan theek hai"; anything longer is the caller actually talking


def _words(text: str) -> list[str]:
    # Strip punctuation (। . , ? !) by Unicode category: \w would also eat Devanagari vowel signs.
    cleaned = "".join(" " if unicodedata.category(c)[0] == "P" else c for c in text.lower())
    return [re.sub(r"(.)\1+", r"\1", w) for w in cleaned.split()]


def is_backchannel(text: str) -> bool:
    words = _words(text)
    return 0 < len(words) <= _MAX_WORDS and all(w in _BACKCHANNELS for w in words)


def should_interrupt(
    speech_ms: float,
    transcript: str,
    *,
    min_speech_ms: float = 250,
    max_backchannel_ms: float = 1000,
) -> bool:
    """Whether caller speech heard while the agent talks should stop the agent.

    `transcript` is the latest interim text for this burst of speech, possibly still empty.
    """
    if speech_ms < min_speech_ms:
        return False
    if not _words(transcript):
        # STT hasn't caught up; speech this long is not a backchannel.
        return speech_ms >= max_backchannel_ms
    return not is_backchannel(transcript)
