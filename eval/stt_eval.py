"""BL-06/20: evaluate manifest clips on Groq Whisper or Sarvam realtime, paced like live audio."""

import argparse
import asyncio
import json
import re
import sys
import unicodedata
from contextlib import AsyncExitStack
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from groq import AsyncGroq

from bolo.config import Settings
from bolo.pipeline.denoise import Denoiser
from bolo.pipeline.groq_stt import GroqWhisperStt
from bolo.pipeline.sarvam_stt import DEFAULT_MODE, MODES, SarvamStt, catalog_keyterms
from bolo.pipeline.stages import SttStream, VadEvent
from bolo.pipeline.vad import SileroVad
from bolo.shop.search import NUMBERS, UNITS

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.testset.common import (  # noqa: E402
    ROOT,
    SAMPLE_RATE,
    Clip,
    Item,
    read_audio,
    read_manifest,
    speaker_name,
    utterances,
)
from eval.testset.phone import phone_path  # noqa: E402

CATALOG = Path(__file__).resolve().parents[1] / "src" / "bolo" / "shop" / "catalog.json"


def words(text: str) -> list[str]:
    """Tokens for WER, folded so spelling choices are not counted as recognition errors.

    Romanised Hinglish has no fixed spelling: "paanch sau ml" and "500 ml" are the same
    words, as are "Taaza" and "Taza" or "kilo" and "kg". Number words become digits, units
    one spelling, and repeated Roman letters collapse; both sides are folded the same way.
    Devanagari is kept, so Hindi-script output stays an error against Roman references.
    """
    text = re.sub(r"(\d)([a-z])", r"\1 \2", text.lower())  # "500ml" -> "500 ml"
    out: list[str] = []
    for tok in "".join(" " if unicodedata.category(c).startswith("P") else c for c in text).split():
        if tok == "sau" and out and out[-1].replace(".", "").isdigit():
            out[-1] = f"{float(out[-1]) * 100:g}"  # "paanch sau" -> 500
        elif tok in NUMBERS:
            out.append(f"{NUMBERS[tok]:g}")
        elif tok in UNITS:
            out.append(UNITS[tok])
        else:
            out.append(re.sub(r"([a-z])\1+", r"\1", tok))
    return out


def word_errors(reference: str, transcript: str) -> tuple[int, int]:
    expected, actual = words(reference), words(transcript)
    previous = list(range(len(actual) + 1))
    for i, word in enumerate(expected, 1):
        current = [i]
        for j, other in enumerate(actual, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (word != other)))
        previous = current
    return previous[-1], len(expected)


def wer(reference: str, transcript: str) -> float:
    errors, count = word_errors(reference, transcript)
    return errors / max(1, count)


def product_matches(transcript: str, expected: list[Item]) -> list[bool]:
    """Coarse lexical recall: at least one brand word (or unbranded name word) per item.

    Whole tokens only; no transliteration, aliases, quantities or variant correctness.
    Repeated brands may match multiple expected items. This is not order accuracy.
    """
    catalog = json.loads(CATALOG.read_text())
    labels = {(p["name"], p["size"]): p["brand"] or p["name"] for p in catalog}
    actual = set(words(transcript))
    return [bool(actual.intersection(words(labels[(p["name"], p["size"])]))) for p in expected]


def product_accuracy(transcript: str, expected: list[Item]) -> float | None:
    matches = product_matches(transcript, expected)
    return sum(matches) / len(matches) if matches else None


class TimedVad(SileroVad):
    """Track the acoustic endpoint, excluding the provider segmenter's VAD hangover."""

    def __init__(self, min_silence_ms: float = 400) -> None:
        super().__init__(min_silence_ms=min_silence_ms)
        self.samples = 0
        self.last_end: float | None = None

    def push(self, frame: bytes) -> VadEvent | None:
        self.samples += len(frame) // 2
        event = super().push(frame)
        if event == "speech_end":
            self.last_end = self.samples / SAMPLE_RATE - self.event_lag_ms / 1000
        return event


async def transcribe(
    client: AsyncGroq | None,
    path: Path,
    clip: Clip,
    *,
    settings: Settings | None = None,
    mode: str = DEFAULT_MODE,
    keyterms: list[str] | None = None,
    phone: bool = False,
    denoise: bool = False,
) -> tuple[str, float, str]:
    audio = read_audio(path)
    if phone:
        processed = phone_path(audio.astype(np.float32))
        pcm = np.clip(processed * 32768, -32768, 32767).astype("<i2").tobytes()
    else:
        pcm = (audio * 32768).astype("<i2").tobytes()
    denoiser = Denoiser() if denoise else None
    # Each provider segments with its own VAD: Whisper waits 400 ms of silence, Sarvam's
    # manual endpointing uses the pipeline's 100 ms. TimedVad is that segmenter.
    stt: SttStream
    if settings is not None:
        vad = TimedVad(min_silence_ms=100)
        stt = SarvamStt(settings, vad, mode=mode, keyterms=keyterms or [])
    else:
        assert client is not None
        vad = TimedVad()
        stt = GroqWhisperStt(client, vad)
    loop = asyncio.get_running_loop()
    finals: list[tuple[str, float]] = []

    async def collect() -> None:
        async for transcript in stt.results():
            if transcript.final:
                finals.append((transcript.text, loop.time()))

    collector = asyncio.create_task(collect())
    start = loop.time()
    # Padding the last partial frame and adding 1.2 s silence lets VAD end naturally.
    frames = [pcm[i : i + 640].ljust(640, b"\0") for i in range(0, len(pcm), 640)]
    frames.extend([bytes(640)] * 60)
    try:
        for index, frame in enumerate(frames, 1):
            await asyncio.sleep(max(0.0, start + index * 0.02 - loop.time()))
            if collector.done():
                await collector  # surface provider errors immediately
            await stt.send(denoiser.process(frame) if denoiser else frame)
        if vad.speaking or vad.last_end is None:
            raise ValueError("VAD did not end speech naturally; clip was not force-flushed")
        await stt.close()
        await asyncio.wait_for(collector, timeout=45)
        if not finals:
            raise ValueError("no final transcript")
        endpoint = clip.get("speech_end_seconds", vad.last_end)
        source = "synthetic_source_endpoint" if "speech_end_seconds" in clip else "vad_estimate"
        if not 0 < endpoint <= len(audio) / SAMPLE_RATE:
            raise ValueError("speech endpoint is outside the clip")
        latency_ms = (finals[-1][1] - start - endpoint) * 1000
        if latency_ms < 0:
            raise ValueError("last final preceded speech endpoint; possible missed trailing speech")
        return " ".join(text for text, _ in finals), latency_ms, source
    finally:
        collector.cancel()
        await asyncio.gather(collector, return_exceptions=True)
        await stt.close()


@dataclass
class Result:
    path: str
    utterance_id: str
    condition: str
    voice: str
    reference: str
    transcript: str
    word_errors: int
    reference_words: int
    wer: float
    products_matched: int
    products_expected: int
    product_accuracy: float | None
    latency_ms: float | None
    endpoint_source: str | None
    error: str | None
    phone: bool = False
    denoise: bool = False


def percentiles(values: list[float]) -> dict[str, float | None]:
    return {
        "p50": float(np.percentile(values, 50)) if values else None,
        "p90": float(np.percentile(values, 90)) if values else None,
    }


def summarize(results: list[Result]) -> dict[str, object]:
    summary: dict[str, object] = {}
    for condition in ("quiet", "noisy"):
        rows = [row for row in results if row.condition == condition]
        reference_words = sum(row.reference_words for row in rows)
        products = sum(row.products_expected for row in rows)
        summary[condition] = {
            "clips": len(rows),
            "failures": sum(row.error is not None for row in rows),
            "wer": sum(row.word_errors for row in rows) / reference_words
            if reference_words
            else None,
            "wer_per_clip": percentiles([row.wer for row in rows]),
            "product_accuracy": sum(row.products_matched for row in rows) / products
            if products
            else None,
            "product_accuracy_per_clip": percentiles(
                [row.product_accuracy for row in rows if row.product_accuracy is not None]
            ),
            "latency_ms": percentiles(
                [row.latency_ms for row in rows if row.latency_ms is not None]
            ),
            "latency_samples": sum(row.latency_ms is not None for row in rows),
        }
    return summary


def set_folder(name: str) -> Path:
    if name == "synthetic":
        return ROOT / "audio" / "synthetic"
    if name.startswith("team/"):
        return ROOT / "audio" / "team" / speaker_name(name.removeprefix("team/"))
    raise ValueError("--set must be synthetic or team/<who>")


async def main(args: argparse.Namespace) -> int:
    folder = set_folder(args.set)
    clips = read_manifest(folder)
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        clips = clips[: args.limit]
    if not clips:
        raise ValueError("manifest contains no clips")
    lines = {line["id"]: line for line in utterances()}
    seen: set[tuple[str, str]] = set()
    for clip in clips:
        identity = (clip["utterance_id"], clip["condition"])
        if identity in seen or identity[0] not in lines or identity[1] not in ("quiet", "noisy"):
            raise ValueError(f"invalid or duplicate manifest identity: {identity}")
        seen.add(identity)
        path = (folder / clip["path"]).resolve()
        if not path.is_relative_to(folder.resolve()):
            raise ValueError("manifest audio path escapes set folder")
        read_audio(path)
    settings = Settings()
    if args.provider == "groq" and settings.groq_api_key is None:
        raise ValueError("Set BOLO_GROQ_API_KEY for Groq Whisper transcription")
    if args.provider == "sarvam" and settings.sarvam_api_key is None:
        raise ValueError("Set BOLO_SARVAM_API_KEY for Sarvam transcription")
    results: list[Result] = []
    suffix = f"_sarvam_{args.mode}" if args.provider == "sarvam" else ""
    suffix += "_keyterms" if args.keyterms else ""
    suffix += "_phone" if args.phone else ""
    suffix += "_denoise" if args.denoise else ""
    if args.keyterms and args.provider != "sarvam":
        raise ValueError("--keyterms needs --provider sarvam")
    # The shop is seeded from this file, so these are the terms a live call would send.
    keyterms = catalog_keyterms(json.loads(CATALOG.read_text())) if args.keyterms else None
    output = Path(__file__).parent / "results" / f"stt_{args.set.replace('/', '_')}{suffix}.json"
    output.parent.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        temporary = output.with_suffix(".tmp.json")
        temporary.write_text(
            json.dumps(
                {
                    "set": args.set,
                    "provider": args.provider,
                    "model": "saaras:v4" if args.provider == "sarvam" else "whisper-large-v3-turbo",
                    "mode": args.mode if args.provider == "sarvam" else None,
                    "phone": args.phone,
                    "denoise": args.denoise,
                    "complete": len(results) == len(clips),
                    "planned_clips": len(clips),
                    "notes": "Romanised reference; Devanagari output counts as errors. "
                    "Product score is lexical brand/name recall, not order accuracy. "
                    "Latency includes real-time VAD hangover and API time; "
                    "team endpoints are VAD estimates. Failed clips score as empty transcripts "
                    "and are excluded from latency percentiles.",
                    "summary": summarize(results),
                    "clips": [asdict(row) for row in results],
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n"
        )
        temporary.replace(output)

    print(f"{args.provider}: Devanagari counts as an error against Romanised references.")
    async with AsyncExitStack() as stack:
        client = None
        if args.provider == "groq":
            assert settings.groq_api_key is not None
            client = await stack.enter_async_context(
                AsyncGroq(
                    api_key=settings.groq_api_key.get_secret_value(), timeout=30, max_retries=0
                )
            )
        for clip in clips:
            line = lines[clip["utterance_id"]]
            transcript, latency, endpoint_source, error = "", None, None, None
            try:
                transcript, latency, endpoint_source = await transcribe(
                    client,
                    folder / clip["path"],
                    clip,
                    settings=settings if args.provider == "sarvam" else None,
                    mode=args.mode,
                    keyterms=keyterms,
                    phone=args.phone,
                    denoise=args.denoise,
                )
            except Exception as exc:
                # Never persist provider exception bodies, headers or credentials.
                error = type(exc).__name__
            errors, count = word_errors(line["text"], transcript)
            matches = product_matches(transcript, line["expected"])
            row = Result(
                path=clip["path"],
                utterance_id=clip["utterance_id"],
                condition=clip["condition"],
                voice=clip["voice"],
                reference=line["text"],
                transcript=transcript,
                word_errors=errors,
                reference_words=count,
                wer=wer(line["text"], transcript),
                products_matched=sum(matches),
                products_expected=len(matches),
                product_accuracy=product_accuracy(transcript, line["expected"]),
                latency_ms=latency,
                endpoint_source=endpoint_source,
                error=error,
                phone=args.phone,
                denoise=args.denoise,
            )
            results.append(row)
            save()
            timing = f"{latency:.0f} ms" if latency is not None else "no latency"
            print(
                f"{row.utterance_id} {row.condition}: WER {row.wer:.3f}, {timing}"
                + (f", {error}" if error else ""),
                flush=True,
            )
    print(json.dumps(summarize(results), indent=2))
    print(f"Results: {output}")
    return int(any(row.error for row in results))


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("groq", "sarvam"), default="groq")
    parser.add_argument("--mode", choices=MODES, default=DEFAULT_MODE)
    parser.add_argument("--keyterms", action="store_true", help="Sarvam: catalog brand keyterms")
    parser.add_argument("--phone", action="store_true", help="simulate an 8 kHz G.711 mu-law trunk")
    parser.add_argument(
        "--denoise", action="store_true", help="suppress noise before sending audio"
    )
    parser.add_argument("--set", default="synthetic")
    parser.add_argument("--limit", type=int)
    return parser


if __name__ == "__main__":
    parser = argument_parser()
    try:
        raise SystemExit(asyncio.run(main(parser.parse_args())))
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
