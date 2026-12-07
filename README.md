# Bolo: Hinglish Voice Ordering Agent

A real-time voice agent that takes kirana orders in Hinglish over WebRTC and an Indian phone number, with a 500 ms median voice-to-voice target.

## Docs

- `docs/Bolo Project Explainer.html`: the shareable explainer page (open in any browser)
- `docs/Bolo BRD PRD System Design.docx`: BRD, PRD and system design, with diagrams
- `docs/Bolo Story Points.xlsx`: backlog of 39 stories (137 core points, 23 stretch points)
- `docs/SIP.md`: Indian inbound SIP setup and live-call verification for BL-29

## Live versions on claude.ai

These files are snapshots from 5 December 2026. The live, editable versions are:

- Explainer page: https://claude.ai/artifact/AQMRX2zEe718Sjz3aE8vvE
- BRD, PRD and system design: https://claude.ai/artifact/JegSDmy9jN9Mdzc2a9b8tu
- Story points sheet: https://claude.ai/artifact/LNNVZpxVZUfG7TRdoCfS6u

## Development

```bash
uv sync            # install Python 3.12 deps
cp .env.example .env   # add your keys locally; .env is gitignored
uv run pytest
```

Database tests need a Postgres URL, e.g. `BOLO_TEST_DATABASE_URL=postgresql://localhost/bolo_test uv run pytest`.
Run the shop API locally with `BOLO_DATABASE_URL=... uv run uvicorn bolo.shop.app:app --reload`; it creates its tables and seeds a 100-item sample catalog on start.

CI runs ruff, mypy (strict), pytest and a gitleaks secret scan on every push.

## Deployment

Run the agent workers, LiveKit and Postgres in an India region (for example AWS `ap-south-1` Mumbai) and use providers' India endpoints where offered. Every stage of a turn talks to a provider, so one ocean crossing costs more than the whole 30 ms network budget. Indian phone numbers also require SIP and media to terminate in India (TRAI).

Before answering a call, run `bolo.pipeline.warmup.warm_up(llm, tts)`: it opens the LLM connection and builds the filler cache (which opens the TTS socket) in parallel, so the first turn is as fast as later ones. The provider clients keep idle connections for 120 s, so a turn never pays the TLS handshake again.

## Try a voice call locally

Requires Docker,
Postgres on port 5433, and `BOLO_GROQ_API_KEY` available to `Settings` (environment
or your existing local settings). Set `BOLO_SARVAM_API_KEY` through the same settings
for streaming Bulbul speech. Without it, the demo uses macOS `say` (requires the
`Rishi` or `Lekha` voice installed). In each terminal, set:

```sh
export BOLO_DATABASE_URL=postgresql://postgres@127.0.0.1:5433/bolo_demo
export BOLO_SHOP_URL=http://127.0.0.1:8000
export BOLO_SHOP_API_TOKEN=local-demo-token
export BOLO_LIVEKIT_URL=ws://localhost:7880
export BOLO_LIVEKIT_API_KEY=devkey
export BOLO_LIVEKIT_API_SECRET=secret
export BOLO_GROQ_MODEL=openai/gpt-oss-20b
```

Create the demo database once, then start the shop API (tables/catalog are seeded):

```sh
createdb -h 127.0.0.1 -p 5433 -U postgres bolo_demo
uv run uvicorn bolo.shop.app:app --host 127.0.0.1 --port 8000
```

In a second terminal with the exports above:

```sh
docker compose -f infra/livekit/docker-compose.yml up -d
uv run python -m bolo.demo --room demo --tts sarvam
```

Open <http://localhost:8000/dashboard/call.html>, sign in with `local-demo-token`
at the dashboard if prompted, return to the call page, join room `demo`, allow
the microphone, and talk after the notice/greeting. Use headphones; press
**Enable audio** if the browser blocks playback. Try “do packet Amul Taaza”,
“bas itna hi”, “haan sahi hai”, then “pickup, cash”. Leave to save the call record;
the agent waits for the next caller. Only one caller should use the room at once.
The demo uses customer phone `9999999999`; override with `--phone` if needed.
See real per-turn traces at <http://localhost:8000/dashboard/latency.html>.

TTS defaults to Sarvam when its key is set, otherwise macOS `say`. Sarvam keeps a
Bulbul v4 Flash socket open across phrases and turns and streams 16 kHz PCM through
the existing 0.5 s audio queue. Use `--speaker shubh_enhi_banking` (default),
`--speaker simran_hi_assistant`, or `--speaker ritu_hi_customer` to compare voices.
To use the local macOS voice explicitly, pass `--tts say --voice Rishi` (or `Lekha`).
STT also defaults to Sarvam (Saaras v4 realtime) when its key is set: interim text
streams while the caller speaks, and the final follows about 0.4 s after they stop.
`--stt-mode` picks the final transcript's script: `translit` (romanised, as the
test set is written), `codemix` or `transcribe` (Devanagari). A dropped socket is
reopened and the current utterance replayed. `--stt groq` uses Groq Whisper instead,
which waits for a whole utterance and 400 ms of silence, with no interim results.
The existing Conversation still handles consent, fillers, barge-in, preemption,
and turn detection. Both audio providers remain replaceable through the existing
STT/TTS interfaces.

Stop the agent and API with Ctrl-C, then stop the local LiveKit service:

```sh
docker compose -f infra/livekit/docker-compose.yml down
```
