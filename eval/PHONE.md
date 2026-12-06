# Phone audio (BL-30)

A call over an Indian SIP trunk reaches us as 8 kHz G.711 µ-law. There is no trunk yet
(BL-29), so `eval/testset/phone.py` simulates one: band-limit and resample to 8 kHz,
µ-law encode and decode, resample back to 16 kHz. `--denoise` runs each 20 ms frame
through WebRTC noise suppression (`bolo.pipeline.denoise.Denoiser`, the same code the
demo uses with `BOLO_NOISE_SUPPRESSION=true`) before VAD and STT.

```sh
uv run python eval/stt_eval.py --provider sarvam --mode translit --keyterms \
    --set synthetic --phone [--denoise]
uv run python eval/stt_report.py --set synthetic --set team/ojas
```

## Results (2026-12-07, Sarvam Saaras v4 `translit` + catalog keyterms)

All rows were run the same night; Sarvam's time to final varies by about 150 ms between
nights, so compare latency only within this table.

| Set | Condition | Path | WER | Products | End→final p50 / p90 |
|---|---|---|---:|---:|---:|
| team/ojas (17 real) | quiet | wideband | 1.1% | 90.5% | 250 / 277 ms |
| | | phone | 0.6% | 90.5% | 252 / 301 ms |
| | | phone + denoise | 1.7% | 90.5% | 250 / 271 ms |
| synthetic (50) | quiet | wideband | 5.9% | 88.9% | 278 / 309 ms |
| | | wideband + denoise | 6.8% | 88.9% | 282 / 324 ms |
| | | phone | 6.7% | 88.9% | 292 / 340 ms |
| | | phone + denoise | 5.9% | 88.9% | 292 / 329 ms |
| synthetic (50) | noisy | wideband | 8.6% | 87.0% | 253 / 284 ms |
| | | wideband + denoise | 9.3% | 87.0% | 264 / 299 ms |
| | | phone | 11.4% | 85.2% | 258 / 312 ms |
| | | phone + denoise | 10.8% | 87.0% | 261 / 300 ms |

## Reading the results

- **Quiet speech survives the phone path.** Real voice and synthetic quiet clips lose
  nothing on product names; WER moves within a word or two.
- **Noise plus the phone path is the weak spot:** synthetic noisy WER 8.6% → 11.4%,
  products 87.0% → 85.2% (one item).
- **Noise suppression helps only there.** On phone + noise it wins the item back and
  trims WER (11.4% → 10.8%). On wideband audio it slightly hurts (8.6% → 9.3% noisy),
  because Saaras already copes with shop noise and the suppressor clips some speech.
- **No latency cost:** neither the phone path nor the suppressor moves time to final.

**Decision:** keep `noise_suppression` off for web calls; turn it on for the SIP path
once BL-29 exists, and re-run this table on real trunk recordings then.

**Limits:** simulated trunk (no packet loss, jitter or carrier AGC); one real speaker,
quiet only; the noisy clips are synthetic voices over mixed kirana noise.
