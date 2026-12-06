"""Hinglish quantity parsing and query cleaning for catalog search."""

import re
from dataclasses import dataclass

NUMBERS = {
    "ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5,
    "chhe": 6, "chhah": 6, "saat": 7, "aath": 8, "nau": 9, "das": 10, "gyarah": 11,
    "barah": 12, "pandrah": 15, "bees": 20, "pachchis": 25, "pachas": 50, "sau": 100,
    "aadha": 0.5, "adha": 0.5, "aadhi": 0.5, "pauna": 0.75, "sava": 1.25, "dedh": 1.5,
    "dhai": 2.5, "dhaai": 2.5, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "half": 0.5,
}  # fmt: skip

UNITS = {
    "kg": "kg", "kilo": "kg", "kilos": "kg", "kilogram": "kg", "kgs": "kg",
    "g": "g", "gm": "g", "gms": "g", "gram": "g", "grams": "g",
    "l": "l", "ltr": "l", "litre": "l", "liter": "l", "litres": "l",
    "ml": "ml",
    "packet": "pack", "packets": "pack", "pack": "pack", "pkt": "pack", "dabba": "pack",
    "dozen": "dozen", "darjan": "dozen",
    "piece": "pcs", "pieces": "pcs", "pcs": "pcs", "pc": "pcs",
}  # fmt: skip

# Words in an order sentence that never name a product.
FILLER = {
    "bhaiya", "bhai", "ji", "haan", "dena", "de", "do", "dijiye", "chahiye", "bhej", "bhejo",
    "dedo", "aur", "wala", "wali", "vala", "ka", "ki", "ke", "please", "plz", "mujhe", "hume",
    "humein", "add", "karo", "kar", "bhi", "sirf", "bas", "na", "hai", "bhejna",
}  # fmt: skip

_TO_BASE = {"kg": ("g", 1000), "g": ("g", 1), "l": ("ml", 1000), "ml": ("ml", 1)}


@dataclass(frozen=True)
class Quantity:
    amount: float
    unit: str | None  # kg, g, l, ml, pack, dozen, pcs, or None for a bare count


@dataclass(frozen=True)
class ParsedQuery:
    text: str  # what to search for
    quantity: Quantity | None


def _number(tok: str) -> float | None:
    if re.fullmatch(r"\d+(?:\.\d+)?", tok):
        return float(tok)
    return NUMBERS.get(tok)


def parse(query: str) -> ParsedQuery:
    # "5kg" -> "5 kg", "500ml" -> "500 ml"
    # STT punctuates ("kar do. Bas."): drop sentence marks so fillers still match, but keep
    # decimal points ("1.5 kilo").
    text = re.sub(r"[,?!।]|\.(?!\d)", " ", query.lower())
    toks = re.sub(r"(\d)([a-z])", r"\1 \2", text).split()
    qty: Quantity | None = None
    rest: list[str] = []
    i = 0
    while i < len(toks):
        n = _number(toks[i])
        # "do" is both "two" and "give": only a number when a unit or product follows.
        if qty is None and n is not None and i + 1 < len(toks):
            nxt = toks[i + 1]
            if nxt == "sau" and i + 2 < len(toks):  # "dhai sau gram" = 250 g
                n, i = n * 100, i + 1
                nxt = toks[i + 1]
            unit = UNITS.get(nxt)
            if unit:
                qty, i = Quantity(n, unit), i + 2
                continue
            if toks[i] != "do" or nxt not in FILLER:
                qty, i = Quantity(n, None), i + 1
                continue
        if toks[i] not in FILLER and toks[i] not in UNITS:
            rest.append(toks[i])
        i += 1
    return ParsedQuery(" ".join(rest), qty)


def size_in_base(size: str) -> tuple[str, float] | None:
    """'5 kg' -> ('g', 5000); '500 ml' -> ('ml', 500); packs and pieces -> None."""
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(kg|g|l|ml)", size.strip().lower())
    if not m:
        return None
    base, factor = _TO_BASE[m.group(2)]
    return base, float(m.group(1)) * factor


def quantity_in_base(q: Quantity) -> tuple[str, float] | None:
    if q.unit not in _TO_BASE:
        return None
    base, factor = _TO_BASE[q.unit]
    return base, q.amount * factor
