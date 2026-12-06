"""BL-20: p50 and p90 per pipeline stage over the test set, on the real providers.

Each clip is the first caller turn of a fresh call through the real Conversation:
Silero turn-taking, Sarvam STT (with catalog keyterms), the configured Groq LLM with
real tool calls into a throwaway shop, Sarvam TTS with fillers, and a real-time
playout clock. Spans and budgets come from bolo.observability.trace.

    BOLO_EVAL_DATABASE_URL=postgresql://postgres@127.0.0.1:5433/bolo_eval \\
        uv run python eval/latency_report.py --set team/ojas --gap 40

--gap paces calls under Groq's tokens-per-minute limit; a rate-limited retry would
otherwise be measured as LLM latency.
"""

import argparse
import asyncio
import json
import sys
from collections.abc import AsyncIterator
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bolo.config import Settings  # noqa: E402
from bolo.demo import OrderLlm  # noqa: E402
from bolo.dialogue.order import OrderSession  # noqa: E402
from bolo.dialogue.prompt import system_prompt  # noqa: E402
from bolo.dialogue.tools import OrderTools  # noqa: E402
from bolo.observability.trace import summarize  # noqa: E402
from bolo.pipeline.fillers import FillerCache  # noqa: E402
from bolo.pipeline.loadtest import MemorySink, RealtimeAudioOut  # noqa: E402
from bolo.pipeline.orchestrator import Conversation  # noqa: E402
from bolo.pipeline.sarvam_stt import SarvamStt, catalog_keyterms  # noqa: E402
from bolo.pipeline.sarvam_tts import SarvamTts  # noqa: E402
from bolo.pipeline.vad import SileroVad  # noqa: E402
from bolo.pipeline.warmup import warm_up  # noqa: E402
from eval.common import eval_backend  # noqa: E402
from eval.stt_eval import set_folder  # noqa: E402
from eval.testset.common import read_audio, read_manifest  # noqa: E402

FRAME = 640
REPLY_TIMEOUT_S = 25


async def caller(pcm: bytes, sink: MemorySink, turns: int) -> AsyncIterator[bytes]:
    """The clip in real time, then silence until the agent's reply has been traced."""
    frames = [pcm[i : i + FRAME].ljust(FRAME, b"\0") for i in range(0, len(pcm), FRAME)]
    loop = asyncio.get_running_loop()
    start = loop.time()
    for n, frame in enumerate(frames, 1):
        await asyncio.sleep(max(0.0, start + n * 0.02 - loop.time()))
        yield frame
    deadline = loop.time() + REPLY_TIMEOUT_S
    while len(sink.traces) < turns and loop.time() < deadline:
        await asyncio.sleep(0.02)
        yield bytes(FRAME)


async def main(args: argparse.Namespace) -> None:
    settings = Settings()
    folder = set_folder(args.set)
    clips = [c for c in read_manifest(folder) if c["condition"] == "quiet"][: args.limit]
    effort = (settings.groq_reasoning_effort or "default") + (
        "_hints" if settings.catalog_hints else ""
    )
    name = f"latency_{args.set.replace('/', '_')}_{settings.groq_model.split('/')[-1]}_{effort}"
    output = Path(__file__).parent / "results" / f"{name}.json"
    rows: list[dict[str, object]] = []
    traced: list[dict[str, float]] = []  # marks of turns that produced a trace
    tts = SarvamTts(settings)
    try:
        async with eval_backend(groq_retries=2) as (llm, shop):
            keyterms = catalog_keyterms(await shop.products())
            fillers: FillerCache | None = await warm_up(llm, tts)
            print(f"{len(clips)} clips; reasoning_effort={settings.groq_reasoning_effort}")
            for n, clip in enumerate(clips):
                if n:
                    await asyncio.sleep(args.gap)
                sink = MemorySink()
                session = OrderSession(phone="9999999999", call_id=f"latency-{n}")
                tools = OrderTools(session, shop)
                convo = Conversation(
                    call_id=f"latency-{n}",
                    system=system_prompt("Bolo Kirana"),
                    llm=OrderLlm(llm, tools, hints=settings.catalog_hints),  # as the demo
                    vad=SileroVad(),
                    stt=SarvamStt(settings, keyterms=keyterms),
                    tts=tts,
                    audio_out=RealtimeAudioOut(),
                    tools=tools,
                    notice=None,
                    on_caller_turn=session.caller_turn,
                    sink=sink,
                    fillers=fillers,
                )
                audio = read_audio(folder / clip["path"])
                pcm = (audio * 32768).astype("<i2").tobytes()
                await convo.run(caller(pcm, sink, turns=1))
                marks = sink.traces[0].marks_ms() if sink.traces else {}
                reply = next((m["content"] for m in convo.history if m["role"] == "assistant"), "")
                rows.append({"clip": clip["path"], "marks": marks, "reply": reply})
                if marks:
                    traced.append(marks)
                v2v = marks.get("playout_start")
                print(f"{clip['utterance_id']}: voice-to-voice {v2v} ms | {reply[:60]}", flush=True)
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps({"set": args.set, "model": settings.groq_model,
                    "reasoning_effort": settings.groq_reasoning_effort, "turns": rows,
                    "summary": summarize(traced)},
                    indent=2, ensure_ascii=False))  # fmt: skip
    finally:
        await tts.aclose()
    print("\n| Span | Budget | n | p50 | p90 |\n|---|---:|---:|---:|---:|")
    for s in summarize(traced):
        budget = f"{s['budget_ms']} ms" if s["budget_ms"] else "–"
        print(f"| {s['span']} | {budget} | {s['n']} | {s['p50']} | {s['p90']} |")
    print(f"Results: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", default="team/ojas")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--gap", type=float, default=40, help="seconds between calls")
    asyncio.run(main(parser.parse_args()))
