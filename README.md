# Bolo: Hinglish Voice Ordering Agent

A real-time voice agent that takes kirana orders in Hinglish over WebRTC and an Indian phone number, with a 500 ms median voice-to-voice target.

## Docs

- `docs/Bolo Project Explainer.html`: the shareable explainer page (open in any browser)
- `docs/Bolo BRD PRD System Design.docx`: BRD, PRD and system design, with diagrams
- `docs/Bolo Story Points.xlsx`: backlog of 39 stories (137 core points, 23 stretch points)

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
