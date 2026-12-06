"""Runs one call: every stage is its own asyncio task, joined by bounded queues.

    caller audio -> VAD + STT -> end of turn -> LLM (with tools) -> phrase chunker
                 -> phrase queue -> TTS -> audio queue -> audio out

Bounded queues mean a slow stage holds the ones before it back instead of piling up
audio: a full audio queue blocks TTS, a full phrase queue stops the chunker pulling LLM
tokens. Each reply runs in its own task group, so cancelling it (barge-in, BL-15) stops
the LLM, TTS and playout together.
"""

import asyncio
import logging
import time
import unicodedata
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any

from bolo.dialogue.prompt import CONSENT_NOTICE
from bolo.dialogue.speech import speakable
from bolo.dialogue.tools import OrderTools
from bolo.llm.base import ChatTurn, LlmProvider, ToolRunner
from bolo.llm.chunker import phrases
from bolo.observability.trace import TurnTrace
from bolo.pipeline.fillers import APOLOGY, FillerCache
from bolo.pipeline.stages import AudioOut, SttStream, TraceSink, Tts, Vad
from bolo.turns.backchannel import is_backchannel, should_interrupt
from bolo.turns.end_of_turn import HinglishTurnDetector, TurnDetector

log = logging.getLogger(__name__)

FALLBACK = "Maaf kijiye, ek baar phir boliye?"
PHRASE_QUEUE = 4  # phrases waiting for TTS
AUDIO_QUEUE = 25  # TTS chunks waiting for playout (~0.5 s of 20 ms chunks)
TURN_QUEUE = 4  # caller turns waiting while the agent is still replying
FRAME_MS = 20
_DEFAULT_TURN_DETECTOR = HinglishTurnDetector()


class _ProviderFailure(Exception):
    """Stop the active pipeline before playing the emergency line."""


class _ConfirmedTools:
    def __init__(self, tools: ToolRunner, confirmed: asyncio.Event) -> None:
        self.tools, self.confirmed = tools, confirmed

    @property
    def definitions(self) -> list[dict[str, Any]]:
        return self.tools.definitions

    async def run(self, name: str, args: object) -> tuple[str, bool]:
        await self.confirmed.wait()
        return await self.tools.run(name, args)


@dataclass
class _Preempt:
    text: str
    trace: TurnTrace
    history: list[ChatTurn]
    tokens: asyncio.Queue[str | None] = field(default_factory=asyncio.Queue)
    confirmed: asyncio.Event = field(default_factory=asyncio.Event)
    started: bool = False
    failed: bool = False
    first_token_at: float | None = None
    task: asyncio.Task[None] = field(init=False)


def _normalized(text: str) -> str:
    # Keep vowel signs in scripts such as Devanagari; only remove punctuation.
    return " ".join(
        "".join(c for c in text.lower() if not unicodedata.category(c).startswith("P")).split()
    )


class Conversation:
    def __init__(
        self,
        *,
        call_id: str,
        system: str,
        llm: LlmProvider,
        vad: Vad,
        stt: SttStream,
        tts: Tts,
        audio_out: AudioOut,
        tools: ToolRunner | None = None,
        greeting: str | None = None,
        notice: str | None = CONSENT_NOTICE,
        on_caller_turn: Callable[[], None] | None = None,
        on_failure: Callable[[str], Awaitable[None]] | None = None,
        sink: TraceSink | None = None,
        fillers: FillerCache | None = None,
        filler_after: float = 0.3,  # Roughly LLM 150 + TTS 100 + playout 20 ms.
        preempt_after: float | None = 0.1,
        turn_detector: TurnDetector | None = _DEFAULT_TURN_DETECTOR,
        end_threshold: float = 0.5,
        incomplete_wait: float = 0.8,
    ) -> None:
        self.call_id = call_id
        self.system = system
        self.llm, self.vad, self.stt, self.tts, self.audio_out = llm, vad, stt, tts, audio_out
        self.tools = tools
        if isinstance(tools, OrderTools):
            tools.session.call_id = call_id
            on_failure = on_failure or tools.agent_failure
        self.on_failure = on_failure
        self._llm_failures = 0
        self._tts_failed = False
        self._output_failed = False
        self.greeting = greeting
        self.notice = notice
        self.notice_played = False  # for the call record: the notice was heard in full
        self.on_caller_turn = on_caller_turn  # e.g. OrderSession.caller_turn
        self.sink = sink
        self.fillers, self.filler_after = fillers, filler_after
        self._previous_filler = False
        self.preempt_after = preempt_after
        self.turn_detector = turn_detector
        self.end_threshold, self.incomplete_wait = end_threshold, incomplete_wait
        self._end_task: asyncio.Task[None] | None = None
        self._preempt: _Preempt | None = None
        self._input_closed = False
        self.history: list[ChatTurn] = []
        self._turns: asyncio.Queue[tuple[str, TurnTrace] | None] = asyncio.Queue(TURN_QUEUE)
        self._turn_no = 0
        # Caller-side state for the end-of-turn rule.
        self._speaking = False
        self._heard_speech_end = False
        self._finals: list[str] = []
        self._interim = ""
        self._trace: TurnTrace | None = None
        self._speech_end_at = 0.0
        self._final_at = 0.0
        self._speech_frames = 0
        self._background: set[asyncio.Task[None]] = set()
        # The reply being spoken (or thought about), and its trace, for barge-in.
        self._reply: asyncio.Task[None] | None = None
        self._reply_trace: TurnTrace | None = None

    async def run(self, audio_in: AsyncIterator[bytes]) -> None:
        try:
            await self._run(audio_in)
        except Exception:
            log.exception("call %s: pipeline failed; ending with a callback", self.call_id)
            # The task group has cancelled and joined the providers before emergency playout.
            if not self._output_failed:
                try:
                    await self.audio_out.clear()
                    await self._apologize()
                except Exception:
                    log.exception("call %s: emergency playout failed", self.call_id)
            if self.on_failure:
                try:
                    last = next(
                        (m["content"] for m in reversed(self.history) if m["role"] == "user"), ""
                    )
                    await self.on_failure(
                        ("Call interrupted by a provider failure. Please call back. " + last)[:500]
                    )
                except Exception:
                    log.exception("call %s: callback message could not be saved", self.call_id)

    async def _apologize(self) -> None:
        if not self._tts_failed:
            try:
                async with aclosing(self.tts.synthesize(APOLOGY)) as stream:
                    async for audio in stream:
                        await self._play(audio)
                self.history.append({"role": "assistant", "content": APOLOGY})
                return
            except Exception:
                if self._output_failed:
                    raise
                log.exception("call %s: apology TTS failed; using cached audio", self.call_id)
        if self.fillers and self.fillers.apology:
            for audio in self.fillers.apology:
                await self._play(audio)
            self.history.append({"role": "assistant", "content": APOLOGY})
        else:
            log.error("call %s: no cached apology available", self.call_id)

    async def _play(self, audio: bytes) -> None:
        try:
            await self.audio_out.play(audio)
        except Exception:
            self._output_failed = True
            log.exception("call %s: audio output failed", self.call_id)
            raise

    async def _run(self, audio_in: AsyncIterator[bytes]) -> None:
        """Runs until the caller's audio ends (hang-up), then finishes the reply in progress."""
        try:
            async with asyncio.TaskGroup() as tg:
                tg.create_task(self._respond())
                listener = tg.create_task(self._listen())
                await self._pump(audio_in)
                self._input_closed = True
                await self._cancel_preempt()
                await self.stt.close()
                await listener
                if self._end_task:
                    await self._end_task
                await self._turns.put(None)
        finally:
            if self._end_task:
                self._end_task.cancel()
                await asyncio.gather(self._end_task, return_exceptions=True)
            await self._cancel_preempt()
            if not self._input_closed:
                try:
                    await self.stt.close()
                except Exception:
                    log.exception("call %s: STT close failed", self.call_id)
            if self._background:
                await asyncio.gather(*self._background, return_exceptions=True)

    # --- caller side ---------------------------------------------------------------------

    async def _pump(self, audio_in: AsyncIterator[bytes]) -> None:
        async for frame in audio_in:
            event = self.vad.push(frame)
            if event == "speech_start":
                self._speaking, self._heard_speech_end = True, False
                self._cancel_end_turn()
                await self._cancel_preempt()
                self._speech_frames = 0
                if self._trace is None:
                    self._turn_no += 1
                    self._trace = TurnTrace(self.call_id, self._turn_no)
            elif event == "speech_end":
                self._speaking, self._heard_speech_end = False, True
                self._speech_end_at = time.monotonic() - self.vad.event_lag_ms / 1000
                self._end_turn_if_ready()
                await self._schedule_preempt()
            if self._speaking:
                self._speech_frames += 1
                await self._barge_in_if_needed()
            await self.stt.send(frame)

    def _agent_busy(self) -> bool:
        # A reply already being cancelled isn't busy: frames arriving before it unwinds
        # must not cancel and clear again.
        r = self._reply
        return r is not None and not r.done() and not r.cancelling()

    async def _barge_in_if_needed(self) -> None:
        # Measured in frames, not wall time: audio can arrive in bursts.
        heard = self._interim or " ".join(self._finals)
        if self._agent_busy() and should_interrupt(self._speech_frames * FRAME_MS, heard):
            assert self._reply is not None
            reply = self._reply
            if self._reply_trace:  # before the wait: the reply's cleanup clears the reference
                self._reply_trace.interrupted = True
            reply.cancel()
            # Let LLM, TTS and playout unwind before clearing, or a chunk already on its way
            # can still be played after clear(); this takes a few loop ticks, not real time.
            await asyncio.wait([reply])
            await self._cancel_preempt()
            try:
                await self.audio_out.clear()
            except Exception:
                self._output_failed = True
                log.exception("call %s: audio output clear failed", self.call_id)
                raise

    async def _listen(self) -> None:
        async for t in self.stt.results():
            self._cancel_end_turn()
            if not t.final:
                self._interim = t.text
                await self._schedule_preempt()
                continue
            self._interim = ""
            if t.text.strip():
                self._finals.append(t.text.strip())
                self._final_at = time.monotonic()
            self._end_turn_if_ready()
            if self._trace is not None:
                await self._schedule_preempt()

    async def _cancel_preempt(self) -> None:
        preempt, self._preempt = self._preempt, None
        if preempt:
            await self._stop_preempt(preempt)

    async def _stop_preempt(self, preempt: _Preempt) -> None:
        preempt.task.cancel()
        await asyncio.gather(preempt.task, return_exceptions=True)

    async def _schedule_preempt(self) -> None:
        text = " ".join([*self._finals, self._interim]).strip()
        if self._preempt and _normalized(self._preempt.text) == _normalized(text):
            # Same words (a repeated interim, or a final that only adds case/punctuation)
            # keep the running preemption instead of discarding it.
            return
        await self._cancel_preempt()
        if (
            self.preempt_after is None
            or self._input_closed
            or self._speaking
            or not self._heard_speech_end
            or not text
            or self._trace is None
            or self._agent_busy()
            or not self._turns.empty()
        ):
            return
        preempt = _Preempt(text, self._trace, list(self.history))
        preempt.task = asyncio.create_task(self._preemptive(preempt))
        self._preempt = preempt

    async def _preemptive(self, preempt: _Preempt) -> None:
        assert self.preempt_after is not None
        await asyncio.sleep(self.preempt_after)
        if not await self._turn_complete(preempt.text):
            return
        preempt.started = True
        tools = _ConfirmedTools(self.tools, preempt.confirmed) if self.tools else None
        history = [*preempt.history, ChatTurn(role="user", content=preempt.text)]
        try:
            async with aclosing(self.llm.stream(self.system, history, tools)) as tokens:
                async for token in tokens:
                    if preempt.first_token_at is None:
                        preempt.first_token_at = time.monotonic()
                    preempt.tokens.put_nowait(token)
        except Exception:
            log.exception("call %s turn %s: LLM failed", self.call_id, preempt.trace.turn_no)
            preempt.failed = True
        finally:
            preempt.tokens.put_nowait(None)

    async def _preempt_tokens(self, preempt: _Preempt) -> AsyncGenerator[str]:
        while (token := await preempt.tokens.get()) is not None:
            if preempt.first_token_at is not None:
                # Commit the actual arrival time only for an accepted run. Discarded tokens
                # must not make a fresh reply's trace look faster than it was.
                preempt.trace.mark("llm_first_token", at=preempt.first_token_at)
            yield token
        if preempt.failed:
            self._llm_failed()
            yield f" {FALLBACK}"
        else:
            self._llm_failures = 0

    def _end_turn_if_ready(self) -> None:
        self._cancel_end_turn()
        if self._speaking or not self._heard_speech_end or self._interim or not self._finals:
            return
        if self._agent_busy() and is_backchannel(" ".join(self._finals)):
            # "haan", "achha" while the agent talks: listening noises, not a turn.
            self._finals, self._trace = [], None
            return
        if self.turn_detector is None:
            self._finish_turn()
        else:
            self._end_task = asyncio.create_task(self._decide_end_turn())

    def _cancel_end_turn(self) -> None:
        if self._end_task:
            self._end_task.cancel()
            self._end_task = None

    async def _turn_complete(self, text: str) -> bool:
        if self.turn_detector is None:
            return True
        try:
            probability = await self.turn_detector.end_probability(list(self.history), text)
            return probability >= self.end_threshold
        except Exception:
            log.exception("call %s: turn detector failed; treating turn as complete", self.call_id)
            return True

    async def _decide_end_turn(self) -> None:
        if not await self._turn_complete(" ".join(self._finals)):
            # Count continued silence from VAD's speech_end, including STT/model latency.
            remaining = self.incomplete_wait - (time.monotonic() - self._speech_end_at)
            await asyncio.sleep(max(0, remaining))
        self._finish_turn()

    def _finish_turn(self) -> None:
        trace = self._trace or TurnTrace(self.call_id, self._turn_no)
        trace.mark("speech_end", at=self._speech_end_at)
        trace.mark("stt_final", at=self._final_at)
        trace.mark("end_of_turn")
        text, self._finals, self._trace = " ".join(self._finals), [], None
        try:
            self._turns.put_nowait((text, trace))
        except asyncio.QueueFull:
            log.error("call %s: dropped caller turn, %d replies queued", self.call_id, TURN_QUEUE)

    # --- agent side ----------------------------------------------------------------------

    async def _respond(self) -> None:
        if self.notice:
            # Spoken outside the cancellable reply task, so barge-in can't cut it short.
            await self._say(_once(self.notice), TurnTrace(self.call_id, 0), [])
            log.info("call %s agent: %s", self.call_id, self.notice)
            self.notice_played = True
        if self.greeting:
            heard = await self._speak(_once(self.greeting), TurnTrace(self.call_id, 0))
            self.history.append({"role": "assistant", "content": heard or self.greeting})
            log.info("call %s agent: %s", self.call_id, heard or self.greeting)
        while (turn := await self._turns.get()) is not None:
            text, trace = turn
            preempt, self._preempt = self._preempt, None
            try:
                if preempt and not (
                    preempt.started
                    and preempt.trace is trace
                    and _normalized(preempt.text) == _normalized(text)
                    and preempt.history == self.history
                ):
                    await self._stop_preempt(preempt)
                    preempt = None
                if self.on_caller_turn:
                    self.on_caller_turn()
                self.history.append({"role": "user", "content": text})
                log.info("call %s caller: %s", self.call_id, text)
                if preempt:
                    preempt.confirmed.set()
                tokens = self._preempt_tokens(preempt) if preempt else self._think(trace)
                heard = await self._speak(tokens, trace, allow_filler=True)
            finally:
                if preempt:
                    await self._stop_preempt(preempt)
            # Models reject empty assistant turns; "..." keeps the history well-formed.
            self.history.append({"role": "assistant", "content": heard or "..."})
            log.info("call %s agent: %s", self.call_id, heard or "...")
            if self.sink:
                task = asyncio.create_task(self.sink.record(trace))
                self._background.add(task)
                task.add_done_callback(self._background.discard)

    async def _speak(
        self, tokens: AsyncGenerator[str], trace: TurnTrace, *, allow_filler: bool = False
    ) -> str:
        """Speaks a reply as a cancellable task; returns only what reached the caller."""
        heard: list[str] = []
        self._reply_trace = trace
        self._reply = asyncio.create_task(
            self._say(tokens, trace, heard, allow_filler=allow_filler)
        )
        try:
            await self._reply
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():  # type: ignore[union-attr]
                raise  # the call itself is ending, not a barge-in
        finally:
            self._reply = self._reply_trace = None
        return " ".join(heard)

    async def _think(self, trace: TurnTrace) -> AsyncGenerator[str]:
        """LLM tokens for this turn; on any failure the caller hears the fallback line,
        never silence."""
        try:
            async with aclosing(self.llm.stream(self.system, self.history, self.tools)) as tokens:
                async for token in tokens:
                    trace.mark("llm_first_token")
                    yield token
        except Exception:
            log.exception("call %s turn %s: LLM failed", self.call_id, trace.turn_no)
            self._llm_failed()
            yield f" {FALLBACK}"
        else:
            self._llm_failures = 0

    def _llm_failed(self) -> None:
        self._llm_failures += 1
        if self._llm_failures >= 2:
            raise _ProviderFailure("LLM failed twice in a row")

    async def _say(
        self,
        tokens: AsyncGenerator[str],
        trace: TurnTrace,
        heard: list[str],
        *,
        allow_filler: bool = False,
    ) -> None:
        """Speaks a token stream phrase by phrase. A phrase joins `heard` once its first audio
        reaches playout, so after a barge-in the history holds only what the caller heard."""
        phrase_q: asyncio.Queue[str | None] = asyncio.Queue(PHRASE_QUEUE)
        audio_q: asyncio.Queue[tuple[int, str, bytes] | None] = asyncio.Queue(AUDIO_QUEUE)
        playout = asyncio.Lock()
        filler_task: asyncio.Task[None] | None = None
        use_filler = allow_filler and not self._previous_filler and self.fillers is not None
        if allow_filler:
            self._previous_filler = False

        async def fill() -> None:
            await asyncio.sleep(self.filler_after)
            async with playout:
                assert self.fillers is not None
                self._previous_filler = True
                for audio in self.fillers.next():
                    await self._play(audio)

        async def chunk() -> None:
            # Close the token stream explicitly too (and with it the provider's HTTP stream)
            # rather than relying on garbage collection when a reply is cancelled.
            async with aclosing(tokens), aclosing(phrases(tokens)) as stream:
                async for phrase in stream:
                    trace.mark("first_phrase")
                    await phrase_q.put(speakable(phrase))
            await phrase_q.put(None)

        async def voice() -> None:
            n = 0
            while (phrase := await phrase_q.get()) is not None:
                n += 1
                # A retry restarts the phrase even if part of it already played: hearing its
                # start twice beats ending the call over one TTS hiccup.
                for attempt in range(2):
                    try:
                        # Cancellation can happen in put(), while the generator is paused
                        # at yield. Close it now so the provider discards queued audio.
                        async with aclosing(self.tts.synthesize(phrase)) as stream:
                            async for audio in stream:
                                trace.mark("tts_first_audio")
                                await audio_q.put((n, phrase, audio))
                        break
                    except Exception:
                        log.exception("call %s: TTS attempt %d failed", self.call_id, attempt + 1)
                        if attempt == 1:
                            self._tts_failed = True
                            raise _ProviderFailure("TTS failed after retry") from None
            await audio_q.put(None)

        async def play() -> None:
            # shortcut: a phrase counts as heard once it starts playing, even if cut mid-way;
            # word-level truth needs playout timestamps from the transport (BL-07).
            playing = 0
            try:
                while (item := await audio_q.get()) is not None:
                    async with playout:
                        # Acquiring the lock lets an active filler finish before the answer.
                        if filler_task:
                            filler_task.cancel()
                        n, phrase, audio = item
                        if n != playing:
                            playing = n
                            heard.append(phrase)
                        trace.mark("playout_start")
                        await self._play(audio)
            finally:
                if filler_task:
                    filler_task.cancel()

        async with asyncio.TaskGroup() as tg:
            if use_filler:
                filler_task = tg.create_task(fill())
            tg.create_task(chunk())
            tg.create_task(voice())
            tg.create_task(play())


async def _once(text: str) -> AsyncGenerator[str]:
    yield text
