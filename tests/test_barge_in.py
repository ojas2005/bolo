import asyncio
import time

from bolo.pipeline.stages import VadEvent
from tests.test_orchestrator import FakeLlm, FakeOut, FakeStt, FakeTts, ScriptedVad, Sink, frames
from tests.test_orchestrator import conversation as make

LONG_REPLY = " ".join(f"shabd{i}," for i in range(60))  # 60 phrases, 180 chunks, ~1.8 s


class TimedVad(ScriptedVad):
    """Records when the caller has spoken 250 ms (13 frames) in their second utterance:
    the moment the barge-in rule allows an interrupt."""

    def __init__(self) -> None:
        super().__init__()
        self.utterance = self.frames = 0
        self.decision_at = 0.0

    def push(self, frame: bytes) -> VadEvent | None:
        event = super().push(frame)
        if event == "speech_start":
            self.utterance, self.frames = self.utterance + 1, 0
        if self.speaking:
            self.frames += 1
            if self.utterance == 2 and self.frames == 13:
                self.decision_at = time.perf_counter()
        return event


def setup(second_utterance: str):  # type: ignore[no-untyped-def]
    tts, sink, vad = FakeTts(), Sink(), TimedVad()
    out = FakeOut(tts, delay=0.01)
    llm = FakeLlm([LONG_REPLY, "Haan ji, boliye."], token_delay=0)
    convo = make(llm, FakeStt(["kuch bhi", second_utterance]), tts, out, sink=sink)
    convo.vad = vad
    script = "SSS..." + "." * 100 + "S" * 20 + "..."
    return convo, llm, tts, out, sink, vad, script


async def test_caller_talking_over_the_agent_stops_audio_within_200ms() -> None:
    convo, llm, tts, out, sink, vad, script = setup("ruko ek minute")
    await convo.run(frames(script))

    (cleared,) = out.cleared_at
    assert vad.decision_at and cleared - vad.decision_at < 0.2
    reply_audio = [t for t, chunk in out.played if chunk.startswith(b"shabd")]
    assert len(reply_audio) < 180, "the long reply must be cut short"
    assert max(reply_audio) <= cleared, "no reply audio after the barge-in"
    print(f"audio stopped {1000 * (cleared - vad.decision_at):.1f} ms after the barge-in point")

    agent, caller = [[m["content"] for m in convo.history if m["role"] == r]
                     for r in ("assistant", "user")]  # fmt: skip
    heard = agent[0].split()
    assert 0 < len(heard) < 60 and LONG_REPLY.startswith(agent[0]), "only what was heard"
    assert caller == ["kuch bhi", "ruko ek minute"]
    assert agent[1] == "Haan ji, boliye."
    assert [t.interrupted for t in sink.traces] == [True, False]


async def test_backchannel_while_the_agent_talks_changes_nothing() -> None:
    convo, llm, tts, out, sink, vad, script = setup("haan ji")
    await convo.run(frames(script))
    assert out.cleared_at == []
    assert len(out.played) == 180
    assert [m["content"] for m in convo.history if m["role"] == "user"] == ["kuch bhi"]
    assert convo.history[-1] == {"role": "assistant", "content": LONG_REPLY}
    assert len(llm.histories) == 1 and sink.traces[0].interrupted is False


async def test_a_burst_of_audio_clears_playout_once() -> None:
    convo, llm, tts, out, sink, vad, script = setup("ruko ek minute")

    async def bursty():  # type: ignore[no-untyped-def]
        async for frame in frames(script[:106]):
            yield frame
        for ch in script[106:]:  # the interrupting speech arrives as a burst: one loop tick each
            await asyncio.sleep(0)
            yield b"S" if ch == "S" else b"."

    await convo.run(bursty())
    assert len(out.cleared_at) == 1
