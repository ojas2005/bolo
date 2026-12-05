import pytest

from bolo.dialogue.speech import amount_issues, speakable


@pytest.mark.parametrize(
    ("raw", "spoken"),
    [
        ("Total Rs. 354 hai.", "Total 354 rupaye hai."),
        ("Total Rs 354", "Total 354 rupaye"),
        ("₹354", "354 rupaye"),
        ("₹ 1,250/-", "1250 rupaye"),
        ("INR 54.50 hua", "54 rupaye 50 paise hua"),
        ("Rs.27.00", "27 rupaye"),
        ("₹9.5", "9 rupaye 50 paise"),
        ("5kg atta aur 500 g besan", "5 kilo atta aur 500 gram besan"),
        ("1 ltr tel, 6 pcs ande", "1 litre tel, 6 piece ande"),
        ("354 rupaye, 2 packet", "354 rupaye, 2 packet"),  # already speakable: untouched
        ("Users ko bolo", "Users ko bolo"),
        ("Total Rs. 354, delivery free", "Total 354 rupaye, delivery free"),
        ("₹1,25,000", "125000 rupaye"),
    ],
)
def test_speakable(raw: str, spoken: str) -> None:
    assert speakable(raw) == spoken


def test_amount_issues() -> None:
    assert amount_issues("Total 354 rupaye") == []
    assert amount_issues("Total Rs. 354, ya ₹27") == ["Rs. 354", "₹27"]
    assert amount_issues("54.50 rupaye") == ["54.50 rupa"]
