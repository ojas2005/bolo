# STT bake-off (BL-06)

**Decision: Sarvam Saaras v4 realtime, `translit` mode, is the default STT.** It makes
3–9% word errors where Groq Whisper makes 21–36%, holds up in noise (+1.9 points vs
+7.8), and returns the final transcript about 300 ms sooner. `bolo.demo` and
`SarvamStt` use it by default; `--stt groq` keeps Whisper as the fallback.

The story planned Sarvam vs Deepgram. No Deepgram key was available, so the
comparison is against Groq Whisper (`whisper-large-v3-turbo`), the STT the demo
used before BL-09. Deepgram can be added as another `--provider` in `stt_eval.py`.

## Method

- **Test set:** the 50 BL-05 kirana lines ([testset/README.md](testset/README.md)):
  a synthetic set (four macOS Indian voices, quiet and with 10 dB shop noise) and 17
  real quiet recordings of one team member (kept local, not committed).
- **Audio:** fed in real-time 20 ms frames, as on a call. Whisper segments with a
  400 ms silence VAD; Sarvam uses manual endpointing on the pipeline's 100 ms VAD.
- **WER:** against the romanised references, with spelling choices folded on both
  sides (number words to digits, unit spellings, repeated letters). Devanagari
  output counts as errors, which is why `transcribe` and `codemix` score badly.
- **Products:** share of expected items whose brand (or name) word appears in the
  transcript. Coarse: "Aashirwad" does not match "Aashirvaad".
- **End→final:** from the end of speech to the final transcript.

Rebuild the tables from the saved runs (every transcript is re-scored with the
current scoring) after running `eval/stt_eval.py` for each provider and mode:

```sh
uv run python eval/stt_report.py --set synthetic --set team/ojas
```

## Results (2026-12-06)

### synthetic

| Provider / mode | Condition | Clips | WER | Products | End→final p50 / p90 | Failures |
|---|---|---:|---:|---:|---:|---:|
| Groq Whisper | quiet | 50 | 28.5% | 74.1% | 712 / 904 ms | 0 |
| Groq Whisper | noisy | 50 | 36.3% | 64.8% | 690 / 814 ms | 0 |
| Sarvam transcribe | quiet | 50 | 86.7% | 0.0% | 441 / 457 ms | 0 |
| Sarvam transcribe | noisy | 50 | 87.5% | 0.0% | 414 / 450 ms | 0 |
| Sarvam codemix | quiet | 50 | 51.1% | 61.1% | 435 / 470 ms | 0 |
| Sarvam codemix | noisy | 50 | 51.1% | 61.1% | 413 / 460 ms | 0 |
| Sarvam translit | quiet | 50 | 7.0% | 79.6% | 436 / 477 ms | 0 |
| Sarvam translit | noisy | 50 | 8.9% | 81.5% | 409 / 452 ms | 0 |

### team/ojas

| Provider / mode | Condition | Clips | WER | Products | End→final p50 / p90 | Failures |
|---|---|---:|---:|---:|---:|---:|
| Groq Whisper | quiet | 17 | 21.3% | 85.7% | 705 / 788 ms | 0 |
| Sarvam transcribe | quiet | 17 | 84.5% | 0.0% | 397 / 547 ms | 0 |
| Sarvam codemix | quiet | 17 | 54.0% | 47.6% | 400 / 436 ms | 0 |
| Sarvam translit | quiet | 17 | 3.4% | 81.0% | 412 / 472 ms | 0 |

## Reading the results

- **Accuracy:** `translit` is the only Sarvam mode that writes romanised text, and it
  is far ahead of Whisper on every set. The other two modes hear as well (their
  latency is the same) but write Devanagari, which the references cannot match.
- **Product names:** Sarvam leads on the synthetic set (80% vs 74% quiet, 82% vs 65%
  noisy). On the real voice Whisper caught one more item (18 vs 17 of 21), from
  spellings like "Aashirwad". BL-26 adds catalog keyterms to close that gap.
- **Latency:** Sarvam's final lands 410–440 ms after speech ends against ~700 ms.
  Partial text also streams while the caller speaks (Whisper has none).
- **Limits:** one real speaker, quiet only; noisy real recordings and more voices
  are still to come (BL-05). Synthetic voices are robotic, so absolute WERs there
  are pessimistic; the ranking held on the real voice.
