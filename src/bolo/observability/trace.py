"""One trace per caller turn: when each pipeline stage happened, and the spans the
PRD's latency budget is set on (web call, median)."""

import math
import time
from dataclasses import dataclass, field
from typing import Literal, get_args

Stage = Literal[
    "speech_end",  # VAD: caller stopped speaking
    "end_of_turn",  # turn manager decided the turn is over
    "stt_final",  # final transcript received
    "llm_first_token",
    "first_phrase",  # first complete phrase sent to TTS
    "tts_first_audio",
    "playout_start",  # first agent audio leaves for the caller
]
STAGES: tuple[Stage, ...] = get_args(Stage)

# (span, from stage, to stage, budget ms or None). The 500 ms voice-to-voice budget includes
# 30 ms of inbound network that the server can't see, so the server-side target is 470.
SPANS: tuple[tuple[str, Stage, Stage, int | None], ...] = (
    ("end_of_turn", "speech_end", "end_of_turn", 150),
    ("final_transcript", "end_of_turn", "stt_final", 50),
    ("llm_first_token", "stt_final", "llm_first_token", None),
    ("llm_first_phrase", "stt_final", "first_phrase", 150),
    ("tts_first_audio", "first_phrase", "tts_first_audio", 100),
    ("playout", "tts_first_audio", "playout_start", 20),
    ("voice_to_voice", "speech_end", "playout_start", 470),
)


@dataclass
class TurnTrace:
    call_id: str
    turn_no: int
    interrupted: bool = False
    _at: dict[Stage, float] = field(default_factory=dict, repr=False)

    def mark(self, stage: Stage, at: float | None = None) -> None:
        """Record when a stage happened (monotonic seconds). The first mark wins, so the
        pipeline can call it on every LLM token and only the first one counts."""
        if stage not in STAGES:
            raise ValueError(f"unknown stage {stage!r}")
        self._at.setdefault(stage, time.monotonic() if at is None else at)

    def marks_ms(self) -> dict[str, float]:
        """Milliseconds since speech_end (or the earliest mark if it is missing)."""
        if not self._at:
            return {}
        zero = self._at.get("speech_end", min(self._at.values()))
        return {s: round((t - zero) * 1000, 1) for s, t in self._at.items()}


def spans(marks: dict[str, float]) -> dict[str, float]:
    """Span durations in ms for the spans whose two stages were both marked.

    A negative span means the stages overlapped (e.g. the LLM started on an interim
    transcript before the final arrived); it costs nothing on the critical path, so it
    counts as 0.
    """
    return {
        name: max(0.0, marks[end] - marks[start])
        for name, start, end, _ in SPANS
        if start in marks and end in marks
    }


def _percentile(sorted_values: list[float], q: float) -> float:
    # Linear interpolation between closest ranks (same as numpy's default).
    k = (len(sorted_values) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (k - lo)


def summarize(traces: list[dict[str, float]]) -> list[dict[str, object]]:
    """p50 and p90 per span across traces, with the span's budget."""
    durations = [spans(t) for t in traces]
    out: list[dict[str, object]] = []
    for name, _, _, budget in SPANS:
        values = sorted(d[name] for d in durations if name in d)
        out.append(
            {
                "span": name,
                "budget_ms": budget,
                "n": len(values),
                "p50": round(_percentile(values, 0.5), 1) if values else None,
                "p90": round(_percentile(values, 0.9), 1) if values else None,
            }
        )
    return out
