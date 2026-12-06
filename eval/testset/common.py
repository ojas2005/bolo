"""Shared test-set schema, PCM format and manifest paths."""

import json
import re
import wave
from pathlib import Path
from typing import NotRequired, TypedDict, cast

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parent
SAMPLE_RATE = 16_000
Audio = NDArray[np.float64]


class Item(TypedDict):
    name: str
    size: str
    qty: int


class Utterance(TypedDict):
    id: str
    text: str
    devanagari: str
    expected: list[Item]
    note: NotRequired[str]


class Clip(TypedDict):
    path: str
    utterance_id: str
    condition: str
    voice: str
    duration: float
    speech_end_seconds: NotRequired[float]


def utterances() -> list[Utterance]:
    return cast(list[Utterance], json.loads((ROOT / "utterances.json").read_text()))


def speaker_name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value):
        raise ValueError("speaker name must be 1–64 letters, digits, underscores or hyphens")
    return value


def read_audio(path: Path) -> Audio:
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError(f"{path}: expected 16 kHz mono 16-bit WAV")
        samples = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(np.float64)
    if not samples.size:
        raise ValueError(f"{path}: empty recording")
    return samples / 32768


def write_audio(path: Path, samples: Audio) -> None:
    if not samples.size or not np.all(np.isfinite(samples)) or np.max(np.abs(samples)) > 1:
        raise ValueError("audio must be nonempty, finite and within [-1, 1]")
    temporary = path.with_suffix(".tmp.wav")
    with wave.open(str(temporary), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes((samples * 32767).astype("<i2").tobytes())
    temporary.replace(path)


def read_manifest(folder: Path) -> list[Clip]:
    return cast(list[Clip], json.loads((folder / "manifest.json").read_text()))


def save_manifest(folder: Path, clips: list[Clip]) -> None:
    temporary = folder / "manifest.tmp.json"
    temporary.write_text(json.dumps(clips, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(folder / "manifest.json")


def clip_entry(path: Path, uid: str, condition: str, voice: str) -> Clip:
    return Clip(
        path=path.name,
        utterance_id=uid,
        condition=condition,
        voice=voice,
        duration=len(read_audio(path)) / SAMPLE_RATE,
    )
