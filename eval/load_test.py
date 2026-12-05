"""BL-33: offline single-worker concurrency acceptance, with modelled providers.

    uv run python eval/load_test.py --calls 5

Real provider latency is measured in BL-20 (requires keys). To measure it later,
replace ScriptedStt, ModelledLlm and ModelledTts at run_load's Conversation wiring
with real provider adapters; keep audio pacing, VAD, turn detection and tracing.
This script never loads credentials or contacts a provider. --notice includes the
consent notice; by default only caller turns are measured. Times are milliseconds
in the report and seconds in the provider latency arguments.
"""

import argparse
import asyncio

from bolo.observability.trace import SPANS, spans
from bolo.pipeline.loadtest import LoadResult, percentile, run_load


def voice_p90(result: LoadResult) -> float:
    return percentile([spans(t.marks_ms())["voice_to_voice"] for t in result.traces], 0.9)


async def main(args: argparse.Namespace) -> int:
    latencies = {
        "stt_final_lag": args.stt_final_lag,
        "ttft": args.ttft,
        "tts_first_audio": args.tts_first_audio,
    }
    one = await run_load(1, notice=args.notice, **latencies)
    many = await run_load(args.calls, notice=args.notice, **latencies)
    print(f"Single worker; modelled providers; {len(one.traces)} vs {len(many.traces)} turns.")
    print(f"| Span (ms) | 1 p50 | 1 p90 | {args.calls} p50 | {args.calls} p90 | Budget |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for baseline, loaded in zip(one.summary, many.summary, strict=True):
        budget = loaded["budget_ms"]
        print(
            f"| {loaded['span']} | {baseline['p50']} | {baseline['p90']} "
            f"| {loaded['p50']} | {loaded['p90']} | {budget if budget is not None else '—'} |"
        )
    print("\n| Event-loop lag (ms) | p50 | p99 | max |")
    print("| --- | ---: | ---: | ---: |")
    for count, result in ((1, one), (args.calls, many)):
        print(
            f"| {count} calls | {percentile(result.lag_samples, 0.5):.2f} "
            f"| {percentile(result.lag_samples, 0.99):.2f} | {max(result.lag_samples):.2f} |"
        )
    budget = next(b for name, _, _, b in SPANS if name == "voice_to_voice")
    assert budget is not None
    failures = []
    if voice_p90(many) > budget:
        failures.append(f"voice_to_voice p90 exceeds {budget} ms")
    if voice_p90(many) - voice_p90(one) > 30:
        failures.append("voice_to_voice p90 increased by more than 30 ms")
    if percentile(many.lag_samples, 0.99) > 20:
        failures.append("event-loop lag p99 exceeds 20 ms")
    print("\n" + ("FAIL: " + "; ".join(failures) if failures else "PASS"))
    return int(bool(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calls", type=int, default=5)
    parser.add_argument("--stt-final-lag", type=float, default=0.05)
    parser.add_argument("--ttft", type=float, default=0.15)
    parser.add_argument("--tts-first-audio", type=float, default=0.10)
    parser.add_argument("--notice", action="store_true")
    try:
        raise SystemExit(asyncio.run(main(parser.parse_args())))
    except ValueError as exc:
        parser.error(str(exc))
