import pytest

from bolo.observability import SPANS, TurnTrace, spans, summarize


def test_marks_are_relative_to_speech_end_and_first_mark_wins() -> None:
    t = TurnTrace("call-1", 3)
    t.mark("speech_end", at=10.0)
    t.mark("end_of_turn", at=10.12)
    t.mark("llm_first_token", at=10.30)
    t.mark("llm_first_token", at=10.45)  # later tokens don't move the first-token time
    assert t.marks_ms() == {"speech_end": 0.0, "end_of_turn": 120.0, "llm_first_token": 300.0}


def test_unknown_stage_is_rejected() -> None:
    with pytest.raises(ValueError):
        TurnTrace("c", 1).mark("lunch")  # type: ignore[arg-type]


def test_spans_follow_the_budget_table_and_clamp_overlap() -> None:
    marks = {
        "speech_end": 0, "end_of_turn": 140, "stt_final": 180, "llm_first_token": 170,
        "first_phrase": 160, "tts_first_audio": 280, "playout_start": 300,
    }  # fmt: skip
    assert spans(marks) == {
        "end_of_turn": 140, "final_transcript": 40,
        "llm_first_token": 0,  # started on an interim transcript, before the final
        "llm_first_phrase": 0, "tts_first_audio": 120, "playout": 20, "voice_to_voice": 300,
    }  # fmt: skip


def test_partial_trace_only_reports_complete_spans() -> None:
    assert spans({"speech_end": 0, "end_of_turn": 90}) == {"end_of_turn": 90}


def test_summary_percentiles_and_budgets() -> None:
    traces = [{"speech_end": 0, "playout_start": float(ms)} for ms in range(100, 1100, 100)]
    summary = {row["span"]: row for row in summarize(traces)}
    v2v = summary["voice_to_voice"]
    assert (v2v["n"], v2v["p50"], v2v["p90"], v2v["budget_ms"]) == (10, 550.0, 910.0, 470)
    assert summary["end_of_turn"] == {
        "span": "end_of_turn", "budget_ms": 150, "n": 0, "p50": None, "p90": None,
    }  # fmt: skip
    assert [row["span"] for row in summarize([])] == [name for name, *_ in SPANS]


def test_llm_spans_start_when_both_the_turn_and_the_final_are_in() -> None:
    # The final transcript lands before the end-of-turn decision: that wait is not the LLM's.
    marks = {"speech_end": 0, "stt_final": 10, "end_of_turn": 136, "llm_first_token": 288,
             "first_phrase": 308, "tts_first_audio": 408, "playout_start": 408}  # fmt: skip
    got = spans(marks)
    assert got["llm_first_token"] == 152 and got["llm_first_phrase"] == 172
    assert got["final_transcript"] == 0 and got["voice_to_voice"] == 408
