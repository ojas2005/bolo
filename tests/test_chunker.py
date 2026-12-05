from collections.abc import AsyncIterator

import pytest

from bolo.llm.chunker import PhraseChunker, phrases

SAMPLES = [
    "Do packet Amul Taaza aur ek kilo Aashirvaad atta. Aur kuch?",
    "Theek hai, atta paanch kilo. Aur kuch chahiye? Hum aaj shaam tak deliver kar denge.",
    "Aapka order: do Amul Taaza, paanch kilo Aashirvaad atta. Total 354.50 rupaye.",
    "Order confirm ho gaya, number 1042. Bees minute mein pahunch jayega. Dhanyavaad!",
    "धन्यवाद। आपका ऑर्डर कन्फर्म हो गया है।",
    "haan ji bilkul hum aapko sabse accha wala basmati chawal aur toor daal dono bhej denge aaj",
]


def run(text: str, step: int) -> list[str]:
    c = PhraseChunker()
    out = [p for i in range(0, len(text), step) for p in c.feed(text[i : i + step])]
    if tail := c.flush():
        out.append(tail)
    return out


@pytest.mark.parametrize("text", SAMPLES)
@pytest.mark.parametrize("step", [1, 3, 1000])  # char-by-char, small tokens, whole reply
def test_invariants(text: str, step: int) -> None:
    out = run(text, step)
    assert len(out[0].split()) <= 8
    assert all(len(p.split()) <= 12 for p in out)
    assert " ".join(out).split() == text.split()  # nothing lost or reordered


def test_splits_on_clause_marks_but_not_decimals() -> None:
    assert run("Theek hai, atta paanch kilo. Total 354.50 rupaye.", 1) == [
        "Theek hai,",
        "atta paanch kilo.",
        "Total 354.50 rupaye.",
    ]


def test_devanagari_danda() -> None:
    assert run("धन्यवाद। फिर मिलेंगे", 2) == ["धन्यवाद।", "फिर मिलेंगे"]


def test_first_phrase_capped_at_8_words() -> None:
    out = run("Do packet Amul Taaza aur ek kilo Aashirvaad atta. Aur kuch?", 1)
    assert out == ["Do packet Amul Taaza aur ek kilo Aashirvaad", "atta.", "Aur kuch?"]


async def test_async_phrases() -> None:
    async def tokens() -> AsyncIterator[str]:
        for t in ["Haan ", "ji, ", "bataiye", " kya chahiye?"]:
            yield t

    assert [p async for p in phrases(tokens())] == ["Haan ji,", "bataiye kya chahiye?"]


def test_rs_abbreviation_stays_with_its_amount() -> None:
    assert run("Total Rs. 354 hai. Aur kuch?", 1) == ["Total Rs. 354 hai.", "Aur kuch?"]
