"""Generate the synthetic stand-in with macOS say; never the acceptance recordings."""

import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval.testset.common import (  # noqa: E402
    ROOT,
    SAMPLE_RATE,
    Audio,
    Clip,
    clip_entry,
    read_audio,
    save_manifest,
    utterances,
    write_audio,
)

VOICES = ("Lekha", "Rishi", "Aman", "Tara")
SEED = 5
SNR_DB = 10.0


def synthesize(text: str, voice: str, path: Path) -> None:
    """Atomic output: an interrupted say must not become a skipped, partial clip."""
    if path.exists():
        read_audio(path)
        return
    with TemporaryDirectory(prefix="bolo-testset-") as directory:
        source = Path(directory) / "speech.wav"
        subprocess.run(
            [
                "say",
                "-v",
                voice,
                "-o",
                str(source),
                "--file-format=WAVE",
                "--data-format=LEI16@16000",
                "--channels=1",
                "--",
                text,
            ],
            check=True,
        )
        samples = read_audio(source)
        active = np.flatnonzero(np.abs(samples) > 0.005)
        if not active.size:
            raise ValueError(f"{voice} produced no audible speech")
        # Keep onset margin; remove synthesizer tail so the known endpoint survives mixing.
        samples = samples[max(0, int(active[0]) - 320) : int(active[-1]) + 1]
        samples *= 0.65 / float(np.max(np.abs(samples)))
        write_audio(path, samples)


def rms(samples: Audio) -> float:
    return float(np.sqrt(np.mean(samples**2)))


def kirana_noise(length: int, others: list[Audio], seed: int) -> Audio:
    """1/f noise with three quieter overlapping voices at seeded circular offsets."""
    if length < 2 or not others or any(not x.size for x in others):
        raise ValueError("noise needs at least two samples and nonempty other clips")
    rng = np.random.default_rng(seed)
    spectrum = np.fft.rfft(rng.normal(size=length))
    spectrum[0] = 0
    spectrum[1:] /= np.sqrt(np.arange(1, len(spectrum)))
    pink = np.fft.irfft(spectrum, n=length)
    pink /= rms(pink)
    babble = np.zeros(length, dtype=np.float64)
    for index in rng.choice(len(others), size=3, replace=len(others) < 3):
        other = others[int(index)]
        offset = int(rng.integers(len(other)))
        layer = other[(np.arange(length) + offset) % len(other)]
        if rms(layer):
            babble += layer / rms(layer)
    if rms(babble):
        babble /= rms(babble)
    return pink + 0.35 * babble


def mix_at_snr(speech: Audio, noise: Audio, snr_db: float = SNR_DB) -> tuple[Audio, Audio]:
    """Return scaled speech and noise separately; common gain prevents clipping."""
    if speech.shape != noise.shape or not speech.size or not rms(speech) or not rms(noise):
        raise ValueError("speech and noise must have equal, nonempty shapes and nonzero RMS")
    scaled = noise * (rms(speech) / (rms(noise) * 10 ** (snr_db / 20)))
    gain = min(1.0, 0.98 / float(np.max(np.abs(speech + scaled))))
    return speech * gain, scaled * gain


def main() -> None:
    if not shutil.which("say"):
        raise SystemExit("Synthetic generation requires macOS say and Lekha, Rishi, Aman, Tara.")
    folder = ROOT / "audio" / "synthetic"
    folder.mkdir(parents=True, exist_ok=True)
    lines = utterances()
    quiet: list[Audio] = []
    for index, line in enumerate(lines):
        voice = VOICES[index % len(VOICES)]
        path = folder / f"{line['id']}-quiet.wav"
        synthesize(line["devanagari"] if voice == "Lekha" else line["text"], voice, path)
        quiet.append(read_audio(path))
        print(f"{line['id']} quiet ({voice})", flush=True)
    clips: list[Clip] = []
    for index, line in enumerate(lines):
        voice = VOICES[index % len(VOICES)]
        speech = quiet[index]
        path = folder / f"{line['id']}-noisy.wav"
        if not path.exists():
            others = quiet[:index] + quiet[index + 1 :]
            noise = kirana_noise(len(speech), others, SEED + index)
            clean, background = mix_at_snr(speech, noise)
            write_audio(path, clean + background)
        for condition in ("quiet", "noisy"):
            clip = clip_entry(
                folder / f"{line['id']}-{condition}.wav", line["id"], condition, voice
            )
            clip["speech_end_seconds"] = len(speech) / SAMPLE_RATE
            clips.append(clip)
        print(f"{line['id']} noisy (10 dB SNR)", flush=True)
    save_manifest(folder, clips)
    print(f"Wrote {len(clips)} manifest entries to {folder / 'manifest.json'}")


if __name__ == "__main__":
    main()
