"""Record real BL-05 clips with the default macOS microphone and immediate playback."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval.testset.common import (  # noqa: E402
    ROOT,
    clip_entry,
    read_audio,
    read_manifest,
    save_manifest,
    speaker_name,
    utterances,
)


def record(path: Path) -> None:
    """Keep ffmpeg's stdin separate from the terminal; q finalizes the WAV header."""
    with (
        TemporaryDirectory(prefix="bolo-recorder-") as directory,
        (Path(directory) / "ffmpeg.log").open("w+") as log,
    ):
        process = subprocess.Popen(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "avfoundation",
                "-i",
                ":default",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=log,
        )
        try:
            input("Recording — press Enter to stop. ")
        finally:
            try:
                process.communicate(b"q\n", timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
        if process.returncode:
            log.seek(0)
            raise RuntimeError(f"ffmpeg failed; check microphone permission: {log.read().strip()}")
    read_audio(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--who", required=True)
    parser.add_argument("--noisy", action="store_true")
    parser.add_argument("--from", dest="start", default="U01")
    args = parser.parse_args()
    try:
        who = speaker_name(args.who)
    except ValueError as exc:
        parser.error(str(exc))
    lines = utterances()
    ids = [line["id"] for line in lines]
    if args.start not in ids:
        parser.error("--from must be U01 through U50")
    for command in ("ffmpeg", "afplay"):
        if not shutil.which(command):
            parser.error(f"{command} is required (record on macOS)")
    condition = "noisy" if args.noisy else "quiet"
    folder = ROOT / "audio" / "team" / who
    folder.mkdir(parents=True, exist_ok=True)
    clips = read_manifest(folder) if (folder / "manifest.json").exists() else []
    for line in lines[ids.index(args.start) :]:
        print(f"\n{line['id']} — {condition}\n{line['text']}\n{line['devanagari']}")
        target = folder / f"{line['id']}-{condition}.wav"
        while True:
            prompt = "Enter: start; q: quit: "
            if target.exists():
                prompt = "Already recorded — Enter: skip; r: re-record; q: quit: "
            choice = input(prompt).strip().lower()
            if choice == "q":
                return
            if target.exists() and choice == "":
                # Recover a manifest entry if interrupted between file and manifest writes.
                entry = clip_entry(target, line["id"], condition, who)
                clips = [clip for clip in clips if clip["path"] != target.name] + [entry]
                save_manifest(folder, sorted(clips, key=lambda clip: clip["path"]))
                break
            if choice not in ("", "r"):
                continue
            with TemporaryDirectory(prefix=".record-", dir=folder) as directory:
                candidate = Path(directory) / "take.wav"
                record(candidate)
                subprocess.run(["afplay", str(candidate)], check=True)
                while True:
                    choice = input("Enter: keep; r: redo; q: quit without saving: ").strip().lower()
                    if choice in ("", "r", "q"):
                        break
                if choice == "q":
                    return
                if choice == "r":
                    continue
                entry = clip_entry(candidate, line["id"], condition, who)
                entry["path"] = target.name
                candidate.replace(target)
                clips = [clip for clip in clips if clip["path"] != target.name] + [entry]
                save_manifest(folder, sorted(clips, key=lambda clip: clip["path"]))
                break


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nStopped; previously kept recordings are saved.")
