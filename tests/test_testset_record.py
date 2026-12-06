import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from eval.testset import record
from eval.testset.common import read_audio, read_manifest, utterances, write_audio


def test_redo_keep_resume_and_preserve_other_condition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(record, "ROOT", tmp_path)
    monkeypatch.setattr(record, "utterances", lambda: utterances()[:2])
    monkeypatch.setattr(record.shutil, "which", lambda command: command)
    takes = []

    def fake_record(path: Path) -> None:
        takes.append(path)
        write_audio(path, np.full(1600, len(takes) / 10))

    monkeypatch.setattr(record, "record", fake_record)
    played = []

    def fake_play(args: list[str], *, check: bool) -> subprocess.CompletedProcess[str]:
        assert args[0] == "afplay" and check
        assert Path(args[1]).is_file()
        played.append(args[1])
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(record.subprocess, "run", fake_play)

    def run(arguments: list[str], answers: list[str]) -> None:
        replies = iter(answers)
        monkeypatch.setattr(sys, "argv", ["record.py", "--who", "teammate", *arguments])
        monkeypatch.setattr("builtins.input", lambda prompt: next(replies))
        record.main()

    run([], ["", "r", "", "", "q"])
    folder = tmp_path / "audio/team/teammate"
    quiet = folder / "U01-quiet.wav"
    assert len(takes) == len(played) == 2
    assert np.mean(read_audio(quiet)) == pytest.approx(0.2, abs=0.0001)
    assert len(read_manifest(folder)) == 1
    original = quiet.read_bytes()
    run([], ["r", "q"])
    assert quiet.read_bytes() == original  # abandoned replacement preserves kept take
    run(["--noisy", "--from", "U02"], ["", ""])
    clips = read_manifest(folder)
    assert [(c["utterance_id"], c["condition"]) for c in clips] == [
        ("U01", "quiet"),
        ("U02", "noisy"),
    ]
    assert clips[0]["duration"] == 0.1
    assert clips[0]["voice"] == "teammate"
    assert quiet.read_bytes() == original
