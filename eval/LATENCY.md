# Latency report (BL-20)

**Target:** web call voice-to-voice p50 ≤ 500 ms, p90 ≤ 800 ms (server side 470 ms).
**Today:** p50 **1963 ms**, p90 **2794 ms**. Not met. The LLM is about 75% of it.

## Method

`eval/latency_report.py` plays each test-set clip as the first caller turn of a fresh
call through the real `Conversation`: Silero turn-taking, Sarvam Saaras STT (`translit`,
catalog keyterms), the Groq LLM with real tool calls into a throwaway shop, Sarvam Bulbul
TTS with fillers, and a real-time playout clock. Spans and budgets are the PRD's
(`bolo.observability.trace.SPANS`). Calls are spaced 40 s apart so Groq's 8k
tokens-per-minute limit does not turn into measured latency.

```sh
BOLO_EVAL_DATABASE_URL=postgresql://postgres@127.0.0.1:5433/bolo_eval \
    uv run python eval/latency_report.py --set team/ojas --limit 10 --gap 40
```

## Results (2026-12-06, `openai/gpt-oss-20b`, 10 real quiet clips)

| Span | Budget | n | p50 ms | p90 ms |
|---|---:|---:|---:|---:|
| end_of_turn | 150 | 10 | 341 | 453 |
| final_transcript | 50 | 10 | 0 | 0 |
| llm_first_token | – | 10 | 1493 | 2052 |
| llm_first_phrase | 150 | 10 | 1499 | 2072 |
| tts_first_audio | 100 | 9 | 88 | 113 |
| playout | 20 | 9 | 0 | 0 |
| **voice_to_voice** | **470** | 9 | **1963** | **2794** |

One of the 10 turns ended without a spoken reply (gpt-oss finished its tool round with
no text; the demo turns that into a retry prompt, this raw run does not).

**Reasoning effort.** The same run with `BOLO_GROQ_REASONING_EFFORT=low`: LLM first token
p50 1212 ms, voice-to-voice p50 1716 ms (−280 ms), but p90 5077 ms and 2 of 10 turns
without a reply. Ten calls cannot separate that from rate-limit noise, and lower effort
may cost order accuracy, so the default stays unset until the task-success eval
(`eval/task_success.py`) confirms it.

## Where the time goes, and what to try

- **LLM, ~1.5 s (no budget hit possible without a change of model or flow).** First
  turns usually run `search_catalog` and `add_item` before the model speaks: 2–3 Groq
  round trips with reasoning. Next levers: a faster non-reasoning model on Groq, low
  reasoning once the eval agrees, letting the model speak its acknowledgement before the
  tool round, and starting the LLM on the stable interim transcript (preemption).
- **End of turn, 341 ms vs 150.** The turn waits for Sarvam's final, which lands about
  0.3–0.4 s after speech ends (manual endpointing on a 100 ms VAD plus Sarvam's flush).
  Preemption on interims would hide most of it.
- **TTS 88 ms, playout under 1 ms:** within budget (BL-12).

Earlier baselines for comparison: BL-03 with Whisper and macOS `say`, 2.3–2.5 s; BL-12
with Sarvam TTS, 1.73 s on a live call; BL-09 with Sarvam STT, 1.4–1.6 s on a live call.

## Catalog hints (fewer LLM rounds)

A probe of single Groq rounds showed each is fast (gpt-oss-20b 250–580 ms, 120b
520–640 ms; low reasoning effort no faster per round, `qwen/qwen3.8-27b` produced
invalid tool calls). The cost is the number of rounds: an ordering turn runs
`search_catalog`, then `add_item`, then speaks.

With `BOLO_CATALOG_HINTS=true` the shop search runs on the caller's words while items are
being taken, and the matches (with the quantity heard, as `search_catalog` reports it)
go beside the state note, so the model can `add_item` directly. A/B on 8 real clips,
both through the demo's `OrderLlm`:

| | Hints off | Hints on |
|---|---:|---:|
| voice_to_voice p50 | 2182 ms | **1609 ms** |
| voice_to_voice p90 | 3206 ms | **2025 ms** |
| llm_first_token p50 | 1599 ms | 1159 ms |
| turns with no reply | 1/8 | 0/8 |

One accuracy warning: on "Amul butter sau gram ka ek packet" the hinted run added the
500 g pack, although the search ranked 100 g first; the unhinted run chose 100 g. The
hint now carries the heard quantity ("heard 100 g"). Hints stay **off** until
`eval/task_success.py` shows order accuracy holds; then they are the largest single
win found so far (about −0.6 s p50).

### Task-success check (2026-12-06, gpt-oss-120b)

`eval/task_success.py` with hints on, into its own results file (the BL-28 baseline is
30/30 without hints), stopped at Groq's daily cap during TS-18: **15/17 (88.2%)**, below
the 90% bar. Both failures came from the hints:

- **TS-10:** "Theek hai, ek pack de do. Bas." names no product; the hint's best match
  (rice, score 0.23) replaced the butter discussed the turn before.
- **TS-15:** "doodh aur Tata regular namak" in one search: Tata Salt fell out of the top
  5 and the model took Tata Rock Salt from the hint instead of searching.

Guards since then: a hint only when the top match scores at least 0.4 (real product
mentions 0.46+, filler lines 0.33 or less), none when the line names several items, and
the search parser drops STT punctuation ("kar do. Bas.") so fillers match. Hints stay
**off**; re-run TS-10, TS-15 and TS-18 to TS-30 with hints when the quota resets. The
guards also narrow the speed-up to single-item turns, so re-measure it then.
