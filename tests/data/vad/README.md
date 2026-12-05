# VAD test audio

Synthetic stand-in for BL-05's recorded test set, so BL-08 can be checked now.

- `clean.wav`: 16 kHz mono 16-bit, 9.3 s. Silence, a Hindi phrase (macOS voice Lekha, hi_IN: "दो पैकेट अमूल ताज़ा दूध चाहिए"), silence, an Indian English phrase (Rishi, en_IN: "and one kilo Aashirvaad atta please"), silence, a short Hindi phrase ("बस इतना ही"), silence.
- `noisy_20db.wav`: the same with white noise at 20 dB SNR (seed 7).
- `labels.json`: exact speech segments in seconds. The clips are assembled from trimmed speech and digital silence, so the labels are known rather than hand-marked.

Rebuild on macOS:

```bash
say -v Lekha -o hi.aiff "दो पैकेट अमूल ताज़ा दूध चाहिए"
say -v Rishi -o en.aiff "and one kilo Aashirvaad atta please"
say -v Lekha -o hi2.aiff "बस इतना ही"
for f in hi en hi2; do afconvert -f WAVE -d LEI16@16000 -c 1 $f.aiff $f.wav; done
uv run python tests/data/vad/build_clips.py . tests/data/vad
```

Synthetic speech has crisp onsets and endings; re-check thresholds on BL-05's real recordings.
