from bolo.observability.trace import STAGES, spans
from bolo.pipeline.loadtest import percentile, run_load


async def test_five_calls_add_no_latency() -> None:
    one = await run_load(1, segments=2)
    five = await run_load(5, segments=2)

    for count, result in ((1, one), (5, five)):
        assert len(result.traces) == count * 2
        for n in range(count):
            turns = [t for t in result.traces if t.call_id == f"load-{n}"]
            assert [t.turn_no for t in turns] == [1, 2]
            assert all(set(t.marks_ms()) == set(STAGES) and not t.interrupted for t in turns)
        assert percentile(result.lag_samples, 0.99) < 20

    baseline = [spans(t.marks_ms())["voice_to_voice"] for t in one.traces]
    loaded = [spans(t.marks_ms())["voice_to_voice"] for t in five.traces]
    assert abs(percentile(loaded, 0.5) - percentile(baseline, 0.5)) <= 30
