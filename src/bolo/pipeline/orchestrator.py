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
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import aclosing

from bolo.dialogue.speech import speakable
from bolo.llm.base import ChatTurn, LlmProvider, ToolRunner
from bolo.llm.chunker import phrases
from bolo.observability.trace import TurnTrace
from bolo.pipeline.fillers import FillerCache
from bolo.pipeline.stages import AudioOut, SttStream, TraceSink, Tts, Vad
from bolo.turns.backchannel import is_backchannel, should_interrupt

log = logging.getLogger(__name__)

FALLBACK = "Maaf kijiye, ek baar phir boliye?"
PHRASE_QUEUE = 4  # phrases waiting for TTS
AUDIO_QUEUE = 25  # TTS chunks waiting for playout (~0.5 s of 20 ms chunks)
TURN_QUEUE = 4  # caller turns waiting while the agent is still replying
FRAME_MS = 20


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
        on_caller_turn: Callable[[], None] | None = None,
        sink: TraceSink | None = None,
        fillers: FillerCache | None = None,
        filler_after: float = 0.3,  # Roughly LLM 150 + TTS 100 + playout 20 ms.
    ) -> None:
        self.call_id = call_id
        self.system = system
        self.llm, self.vad, self.stt, self.tts, self.audio_out = llm, vad, stt, tts, audio_out
        self.tools = tools
        self.greeting = greeting
        self.on_caller_turn = on_caller_turn  # e.g. OrderSession.caller_turn
        self.sink = sink
        self.fillers, self.filler_after = fillers, filler_after
        self._previous_filler = False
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
        """Runs until the caller's audio ends (hang-up), then finishes the reply in progress."""
        async with asyncio.TaskGroup() as tg:
            tg.create_task(self._respond())
            listener = tg.create_task(self._listen())
            await self._pump(audio_in)
            await self.stt.close()
            await listener
            await self._turns.put(None)
        if self._background:
            await asyncio.gather(*self._background, return_exceptions=True)

    # --- caller side ---------------------------------------------------------------------

    async def _pump(self, audio_in: AsyncIterator[bytes]) -> None:
        async for frame in audio_in:
            event = self.vad.push(frame)
            if event == "speech_start":
                self._speaking, self._heard_speech_end = True, False
                self._speech_frames = 0
                if self._trace is None:
                    self._turn_no += 1
                    self._trace = TurnTrace(self.call_id, self._turn_no)
            elif event == "speech_end":
                self._speaking, self._heard_speech_end = False, True
                self._speech_end_at = time.monotonic()
                self._end_turn_if_ready()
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
            self._reply.cancel()
            await self.audio_out.clear()
            if self._reply_trace:
                self._reply_trace.interrupted = True

    async def _listen(self) -> None:
        async for t in self.stt.results():
            if not t.final:
                self._interim = t.text
                continue
            self._interim = ""
            if t.text.strip():
                self._finals.append(t.text.strip())
                self._final_at = time.monotonic()
            self._end_turn_if_ready()

    def _end_turn_if_ready(self) -> None:
        # shortcut: VAD silence plus a settled final transcript ends the turn. BL-14 adds the
        # turn-detection model so a mid-sentence pause ("do packet... aur atta") doesn't.
        if self._speaking or not self._heard_speech_end or self._interim or not self._finals:
            return
        if self._agent_busy() and is_backchannel(" ".join(self._finals)):
            # "haan", "achha" while the agent talks: listening noises, not a turn.
            self._finals, self._trace = [], None
            return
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
        if self.greeting:
            heard = await self._speak(_once(self.greeting), TurnTrace(self.call_id, 0))
            self.history.append({"role": "assistant", "content": heard or self.greeting})
        while (turn := await self._turns.get()) is not None:
            text, trace = turn
            if self.on_caller_turn:
                self.on_caller_turn()
            self.history.append({"role": "user", "content": text})
            heard = await self._speak(self._think(trace), trace, allow_filler=True)
            # Models reject empty assistant turns; "..." keeps the history well-formed.
            self.history.append({"role": "assistant", "content": heard or "..."})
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
            yield f" {FALLBACK}"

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
                    await self.audio_out.play(audio)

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
                try:
                    async for audio in self.tts.synthesize(phrase):
                        trace.mark("tts_first_audio")
                        await audio_q.put((n, phrase, audio))
                except Exception:  # one bad phrase shouldn't end the call (BL-32: fallbacks)
                    log.exception("call %s: TTS failed for %r", self.call_id, phrase)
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
                        await self.audio_out.play(audio)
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
