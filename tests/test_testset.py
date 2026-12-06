import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from eval.stt_eval import product_accuracy, set_folder, wer, word_errors, words
from eval.testset.common import ROOT, SAMPLE_RATE, read_audio, speaker_name, utterances
from eval.testset.synth import kirana_noise, mix_at_snr, rms, synthesize


def test_reference_set_matches_catalog() -> None:
    lines = utterances()
    assert len(lines) == 50
    assert [line["id"] for line in lines] == [f"U{i:02}" for i in range(1, 51)]
    assert len({line["text"] for line in lines}) == 50
    catalog = json.loads((ROOT.parents[1] / "src/bolo/shop/catalog.json").read_text())
    products = {(p["name"], p["size"]) for p in catalog}
    for line in lines:
        assert line["text"].strip() and line["text"].isascii()
        assert line["devanagari"].strip()
        assert any("\u0900" <= char <= "\u097f" for char in line["devanagari"])
        assert not any(char.isascii() and char.isalpha() for char in line["devanagari"])
        for item in line["expected"]:
            assert (item["name"], item["size"]) in products
            assert type(item["qty"]) is int and item["qty"] > 0
        if not line["expected"]:
            assert line["note"].strip()


@pytest.mark.parametrize(
    ("reference", "transcript", "expected"),
    [
        ("Do packet Amul, Taaza!", "do packet AMUL taaza", 0),
        ("ek kilo atta", "do kilo atta", 1 / 3),
        ("ek kilo atta", "ek atta", 1 / 3),
        ("ek kilo atta", "ek kilo atta dena", 1 / 3),
        ("haan sahi hai", "हाँ सही है", 1),
        ("bas", "", 1),
        ("", "", 0),
        ("", "ek do", 2),
    ],
)
def test_wer(reference: str, transcript: str, expected: float) -> None:
    assert wer(reference, transcript) == pytest.approx(expected)


def test_normalization_and_product_accuracy() -> None:
    assert words("Parle-G, haan।") == ["parle", "g", "han"]  # repeated letters fold
    assert word_errors("a b c", "a c d") == (2, 3)
    items = [
        {"name": "Amul Taaza Milk", "size": "500 ml", "qty": 2},
        {"name": "Aashirvaad Atta", "size": "1 kg", "qty": 1},
    ]
    assert product_accuracy("AMUL taaza aur aashirvaad", items) == 1
    assert product_accuracy("Amul doodh", items) == 0.5
    assert product_accuracy("amulya aashirvaadi", items) == 0
    assert product_accuracy("अमूल आशीर्वाद", items) == 0
    assert product_accuracy("haan sahi hai", []) is None
    assert product_accuracy("rajma", [{"name": "Rajma", "size": "500 g", "qty": 1}]) == 1


def test_mix_snr_determinism_and_headroom() -> None:
    t = np.arange(SAMPLE_RATE, dtype=np.float64) / SAMPLE_RATE
    speech = 0.9 * np.sin(2 * np.pi * 200 * t)
    others = [np.sin(2 * np.pi * frequency * t) for frequency in (130, 270, 340)]
    noise = kirana_noise(len(speech), others, seed=5)
    np.testing.assert_array_equal(noise, kirana_noise(len(speech), others, seed=5))
    assert not np.array_equal(noise, kirana_noise(len(speech), others, seed=6))
    clean, background = mix_at_snr(speech, noise)
    assert 20 * np.log10(rms(clean) / rms(background)) == pytest.approx(10, abs=0.5)
    assert np.max(np.abs(clean + background)) <= 0.9800001
    assert np.max(np.abs(clean)) < np.max(np.abs(speech))


@pytest.mark.parametrize("name", ["../x", "/tmp/x", "x/y", "", "..", "a b"])
def test_speaker_paths_cannot_escape(name: str) -> None:
    with pytest.raises(ValueError):
        speaker_name(name)
    with pytest.raises(ValueError):
        set_folder(f"team/{name}")


@pytest.mark.skipif(
    sys.platform != "darwin" or not shutil.which("say"), reason="macOS say required"
)
def test_synthesize_one_clip_and_skip_existing(tmp_path: Path) -> None:
    path = tmp_path / "U01-quiet.wav"
    synthesize(utterances()[0]["devanagari"], "Lekha", path)
    audio = read_audio(path)
    assert len(audio) > SAMPLE_RATE // 2
    assert rms(audio) > 0.001
    before = path.read_bytes(), path.stat().st_mtime_ns
    synthesize("do not replace", "not-an-installed-voice", path)
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
