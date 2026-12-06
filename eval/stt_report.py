"""BL-06: the STT bake-off table, rebuilt from eval/results/stt_*.json.

Every saved transcript is re-scored with the current stt_eval scoring, so runs made
before a scoring change compare fairly. Only clips still in the set's manifest count.

    uv run python eval/stt_report.py --set synthetic --set team/ojas
"""

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.stt_eval import percentiles, product_matches, set_folder, word_errors  # noqa: E402
from eval.testset.common import read_manifest, utterances  # noqa: E402

RESULTS = Path(__file__).parent / "results"
RUNS = [("Groq Whisper", "")] + [
    (f"Sarvam {mode}" + label, f"_sarvam_{mode}" + suffix)
    for label, suffix in (("", ""), (" + keyterms", "_keyterms"))
    for mode in ("transcribe", "codemix", "translit")
]
RUNS = [
    (label + extra_label, suffix + extra_suffix)
    for label, suffix in RUNS
    for extra_label, extra_suffix in (
        ("", ""),
        (" + phone", "_phone"),
        (" + denoise", "_denoise"),
        (" + phone + denoise", "_phone_denoise"),
    )
]


def score(clips: list[dict[str, object]], condition: str) -> dict[str, float | None]:
    expected = {u["id"]: u["expected"] for u in utterances()}
    rows = [c for c in clips if c["condition"] == condition]
    errors = words = matched = items = failures = 0
    latencies: list[float] = []
    for c in rows:
        transcript = str(c["transcript"] or "")
        e, n = word_errors(str(c["reference"]), transcript)
        hits = product_matches(transcript, expected[str(c["utterance_id"])])
        errors, words, matched, items = (
            errors + e,
            words + n,
            matched + sum(hits),
            items + len(hits),
        )
        failures += bool(c["error"])
        if isinstance(c["latency_ms"], int | float):
            latencies.append(float(c["latency_ms"]))
    p = percentiles(latencies)
    return {"clips": len(rows), "wer": errors / words if words else None,
            "products": matched / items if items else None, "p50": p["p50"], "p90": p["p90"],
            "failures": failures}  # fmt: skip


def _pct(value: float | None) -> str:
    return "–" if value is None else f"{value:.1%}"


def _ms(value: float | None) -> str:
    return "–" if value is None else f"{value:.0f}"


def table(name: str) -> str:
    keep = {c["path"] for c in read_manifest(set_folder(name))}
    stem = f"stt_{name.replace('/', '_')}"
    lines = [f"### {name}", "",
             "| Provider / mode | Condition | Clips | WER | Products "
             "| End→final p50 / p90 | Failures |",
             "|---|---|---:|---:|---:|---:|---:|"]  # fmt: skip
    for label, suffix in RUNS:
        path = RESULTS / f"{stem}{suffix}.json"
        if not path.exists():
            continue
        clips = [c for c in json.loads(path.read_text())["clips"] if Path(c["path"]).name in keep]
        for condition in ("quiet", "noisy"):
            s = score(clips, condition)
            if not s["clips"]:
                continue
            lines.append(f"| {label} | {condition} | {s['clips']:.0f} | {_pct(s['wer'])} | "
                         f"{_pct(s['products'])} | {_ms(s['p50'])} / {_ms(s['p90'])} ms | "
                         f"{s['failures']:.0f} |")  # fmt: skip
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", action="append", default=[], dest="sets")
    for name in parser.parse_args().sets or ["synthetic"]:
        print(table(name) + "\n")
