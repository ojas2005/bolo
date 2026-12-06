# BL-05 Hinglish speech test set

Fifty caller utterances for **BL-06 STT bake-off**, **BL-20 latency**,
**BL-26 keyterms**, and **BL-30 phone path**. Each needs a quiet and noisy recording.
The synthetic clips are a development stand-in, **not the acceptance set**.
The team will record and review the real clips later; no human recordings are supplied here.

`utterances.json` is the reference: U01–U50, Romanised Hinglish `text`, the same
spoken line in `devanagari`, and `expected` catalog items with `name`, `size`, `qty`.
Quantities count catalog packs: dedh litre of 500 ml milk is three packs, a darjan
of eggs is two six-egg packs. Corrections state their own context; expected items
are the resulting quantities, not the intermediate or rejected choices. Non-item
lines have `expected: []` and a short `note`. Addresses are fictional examples.

## Record the real set

On macOS with ffmpeg installed and microphone access enabled for the terminal:

```sh
uv run python eval/testset/record.py --who priya
uv run python eval/testset/record.py --who priya --noisy
uv run python eval/testset/record.py --who priya --from U07
```

Use a quiet room for the first pass. For the noisy pass leave a fan, TV, or street
noise audible, while keeping the caller intelligible. Speak naturally as on a
kirana call; do not read stiffly. Keep the words faithful to the displayed
reference. Hold the phone normally when using a phone microphone; select it as
the macOS default input first. The recorder always uses avfoundation's **default
microphone**. A laptop microphone recording does not verify the BL-30 phone path;
capture through the actual phone path separately when it is available.

Both scripts are displayed. Enter starts recording; after the recording prompt,
Enter stops. The take plays back with `afplay`; Enter keeps it, `r` re-records,
and `q` quits without keeping that take. Existing files are skipped on Enter;
choose `r` to replace one. Only a kept take replaces an existing file. Each keep
updates the manifest, so resuming with `--from` or recording the other condition
preserves previous work. Speaker names allow letters, digits, `_`, and `-`.
Listen for truncation, clipping and wrong words before keeping a take. Avoid
recording private conversations in the background.

## Make the synthetic stand-in

```sh
uv run python eval/testset/synth.py
```

Requires macOS `say` with Lekha, Rishi, Aman and Tara installed. Voices rotate in
that order; Lekha reads Devanagari and the other three read Romanised text. Each
utterance produces 16 kHz mono PCM16 WAVs for quiet and noisy conditions. Noisy
clips combine generated pink noise and quieter babble from three *other* quiet
clips at seeded circular offsets, mixed to **10 dB whole-clip RMS SNR**. A common
gain prevents clipping without changing the SNR. Seed 5 plus the utterance index
makes mixing reproducible, including after interrupted runs. `say` output can
vary with installed voice/OS versions. Existing WAVs are validated and skipped;
remove the entire synthetic folder to rebuild after changing references or voices.
Synthetic endpoints are taken from the trimmed clean source, before adding noise.

## Run the STT check

```sh
uv run python eval/stt_eval.py --set synthetic
uv run python eval/stt_eval.py --set team/priya --limit 10
```

The default set is `synthetic`; `--limit` counts manifest clips, not utterances.
`bolo.config.Settings()` loads `BOLO_GROQ_API_KEY` using the existing settings
mechanism. The evaluator calls only Groq Whisper `whisper-large-v3-turbo`, through
the existing `GroqWhisperStt`, with its usual prompt. No chat models are called.
Audio arrives in real-time 20 ms frames plus 1.2 seconds of trailing silence so
the normal 400 ms VAD hangover ends the utterance. Multiple final segments are
joined in order. No forced flush is used to rescue a missing VAD endpoint.

Results include each transcript, errors and per-condition summaries:

- WER uses lowercase words with Unicode punctuation replaced by spaces. Both sides
  are folded so spelling choices are not errors: Hindi number words become digits
  ("paanch sau ml" = "500 ml"), units get one spelling ("kilo" = "kg") and repeated
  Roman letters collapse ("Taaza" = "Taza"). **Devanagari output counts as errors**
  against Romanised references. WER can exceed 100% due to insertions. Aggregate
  WER is total edits / total reference words; p50/p90 use per-clip WER.
- Product-name accuracy is coarse lexical recall: each expected item matches if
  any whole catalog brand word occurs in the transcript, or any catalog name
  word for unbranded products. This does not check sizes, quantities or variants;
  shared brands can match multiple items. Literal English `Eggs`, for example,
  will not match `ande`. Non-item lines have a null score and are excluded from
  product denominators. Aggregate accuracy is matched items / expected items;
  p50/p90 use per-clip accuracy.
- End-of-speech to the last final transcript is in milliseconds, including VAD
  hangover and network/provider time. Synthetic clips use the known clean-source
  endpoint; team clips use the last VAD endpoint with its detection lag removed,
  an estimate requiring human endpoint review for a formal latency acceptance.
  p50/p90 use linear percentiles. This measures STT latency, not voice-to-voice.
- Failed clips count as empty transcripts for accuracy, are excluded from latency
  percentiles, and cause a nonzero exit. Failures and latency sample counts are
  reported. Results are checkpointed after every clip, with a completion flag.

## Layout

```text
eval/testset/
  utterances.json
  common.py, synth.py, record.py
  audio/
    synthetic/                 # ignored; 100 stand-in WAVs + manifest.json
      U01-quiet.wav
      U01-noisy.wav
      ...
    team/<who>/                # real recordings may be committed after review
      U01-quiet.wav
      U01-noisy.wav
      manifest.json
eval/stt_eval.py
eval/results/stt_synthetic.json # ignored
eval/results/stt_team_priya.json
```

A manifest is a JSON list. Each entry has `path` (relative to that manifest's
folder), `utterance_id`, `condition` (`quiet`/`noisy`), `voice` (say voice or teammate
name), and `duration` in seconds. Synthetic entries also carry
`speech_end_seconds`. Paths never depend on the current working directory.
Team recordings remain eligible for later commits; synthetic audio and all eval
results are gitignored. Review the two conditions and all 50 IDs before treating
a teammate's set as complete.
