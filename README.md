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

CI runs ruff, mypy (strict), pytest and a gitleaks secret scan on every push.
