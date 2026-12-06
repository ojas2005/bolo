import json
from pathlib import Path

import httpx
import pytest

from bolo.shop.search import ParsedQuery, Quantity, parse, quantity_in_base, size_in_base

PHRASES = json.loads((Path(__file__).parent / "data" / "search_phrases.json").read_text())


@pytest.mark.parametrize(
    ("query", "text", "qty"),
    [
        ("do packet amul taaza doodh", "amul taaza doodh", Quantity(2, "pack")),
        ("paanch kilo aashirvaad atta", "aashirvaad atta", Quantity(5, "kg")),
        ("5kg atta", "atta", Quantity(5, "kg")),
        ("dhai sau gram jeera", "jeera", Quantity(250, "g")),
        ("aadha kilo besan", "besan", Quantity(0.5, "kg")),
        ("char maggi", "maggi", Quantity(4, None)),
        ("ek darjan ande", "ande", Quantity(1, "dozen")),
        ("bhaiya atta bhej do", "atta", None),  # trailing "do" means "give", not two
        ("Amul Gold", "amul gold", None),
        ("Maggi chaar packet kar do. Bas.", "maggi", Quantity(4, "pack")),  # STT punctuation
        ("Theek hai, ek pack de do. Bas.", "theek", Quantity(1, "pack")),
        ("1.5 kilo atta?", "atta", Quantity(1.5, "kg")),  # a decimal point is not a full stop
    ],
)
def test_parse(query: str, text: str, qty: Quantity | None) -> None:
    assert parse(query) == ParsedQuery(text, qty)


def test_sizes_compare_in_base_units() -> None:
    assert size_in_base("5 kg") == quantity_in_base(Quantity(5, "kg")) == ("g", 5000)
    assert size_in_base("500 ml") == quantity_in_base(Quantity(0.5, "l"))
    assert size_in_base("6 pcs") is None


async def test_top5_hit_rate_at_least_95_percent(shop: httpx.AsyncClient) -> None:
    misses = []
    for p in PHRASES:
        r = await shop.get("/products/search", params={"q": p["phrase"]})
        assert r.status_code == 200
        hits = r.json()["results"]
        if not any(h["name"] == p["name"] and p["size"] in (None, h["size"]) for h in hits):
            misses.append((p["phrase"], [h["name"] for h in hits]))
    rate = 1 - len(misses) / len(PHRASES)
    assert rate >= 0.95, f"top-5 hit rate {rate:.0%}, misses: {misses}"


async def test_quantity_picks_matching_pack_first(shop: httpx.AsyncClient) -> None:
    cases = [("paanch kilo aashirvaad atta", "5 kg"), ("ek kilo aashirvaad atta", "1 kg")]
    for phrase, size in cases:
        body = (await shop.get("/products/search", params={"q": phrase})).json()
        assert (body["results"][0]["name"], body["results"][0]["size"]) == ("Aashirvaad Atta", size)


async def test_search_validates_query(shop: httpx.AsyncClient) -> None:
    assert (await shop.get("/products/search", params={"q": ""})).status_code == 422
