import pytest

from bolo.turns.backchannel import is_backchannel, should_interrupt

BACKCHANNELS = [
    "haan", "Haan.", "haaan", "haan ji", "hanji", "achha", "acha", "accha", "achhaa",
    "hmm", "hmmm", "mm", "ji", "ok", "theek hai", "thik hai", "haan haan", "achha achha",
    "bilkul", "haan theek hai", "हाँ", "जी", "अच्छा", "हम्म", "ठीक है", "हाँ जी",
]  # fmt: skip

INTERRUPTIONS = [
    "nahi", "ruko", "wait", "haan wait", "haan bhaiya ek aur cheez", "bas itna hi",
    "achha ek kilo aur", "atta paanch kilo kar do", "nahi nahi", "hello",
    "haan haan haan haan haan", "नहीं", "रुको",
]  # fmt: skip


@pytest.mark.parametrize("text", BACKCHANNELS)
def test_backchannels_never_stop_the_agent(text: str) -> None:
    assert is_backchannel(text)
    for ms in (300, 600, 1500):
        assert not should_interrupt(ms, text)


@pytest.mark.parametrize("text", INTERRUPTIONS)
def test_real_speech_interrupts(text: str) -> None:
    assert not is_backchannel(text)
    assert should_interrupt(300, text)


def test_short_bursts_never_interrupt() -> None:
    assert not should_interrupt(200, "nahi")
    assert not should_interrupt(100, "")


def test_empty_transcript_waits_for_stt_then_interrupts() -> None:
    assert not should_interrupt(400, "")
    assert should_interrupt(1000, "")


def test_empty_and_punctuation_are_not_backchannels() -> None:
    assert not is_backchannel("")
    assert not is_backchannel("...")
