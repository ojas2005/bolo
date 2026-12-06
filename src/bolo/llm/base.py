from collections.abc import AsyncGenerator, Sequence
from typing import Any, Literal, Protocol, TypedDict


class ChatTurn(TypedDict):
    role: Literal["user", "assistant"]
    content: str


class LlmRefusal(Exception):
    """The model declined to answer; the pipeline should speak a fallback line."""


# gpt-oss makes one call per round: "bread, butter, 6 ande, delivery B-204, cash" in one breath
# is 3 searches + 3 adds + fulfilment = 7-8 rounds (BL-28 TS-24). Past 12 it is a loop.
MAX_TOOL_ROUNDS = 12
# Turns are seconds apart; httpx's 5 s default would redo the TLS handshake on most turns.
KEEPALIVE_S = 120.0


class ToolLoopError(Exception):
    """The model kept calling tools without finishing the reply."""


class QuestionGate:
    """Ends the spoken reply at its first question: the caller answers next.

    Prompts ask models to stop after a question, but some (seen with gpt-oss on Groq) keep
    going and even answer for the caller. Text after the first "?" is not spoken; providers
    still read the rest of the round so tool calls in it run, then start no new round.
    """

    def __init__(self) -> None:
        self.asked = False

    def feed(self, text: str) -> str:
        if self.asked:
            return ""
        if (i := text.find("?")) >= 0:
            self.asked = True
            return text[: i + 1]
        return text


class ToolRunner(Protocol):
    """Tools the model may call during a reply. Definitions use JSON Schema inputs."""

    @property
    def definitions(self) -> list[dict[str, Any]]: ...

    async def run(self, name: str, args: object) -> tuple[str, bool]:
        """Run one call; returns (result text for the model, is_error). Never raises."""
        ...


class LlmProvider(Protocol):
    """Streams reply text as it is generated.

    Cancellation contract: cancelling the task that iterates `stream` must close the
    upstream request promptly, so providers wrap the request in `async with`. Callers that may
    stop early without cancelling must iterate under `contextlib.aclosing(...)` so the request
    is closed at once instead of at garbage collection.

    With `tools`, the provider runs the model's tool calls inside the reply and keeps streaming
    the spoken text; only text goes back into `history`.
    """

    def stream(
        self, system: str, history: Sequence[ChatTurn], tools: ToolRunner | None = None
    ) -> AsyncGenerator[str]: ...

    async def warm(self) -> None:
        """Open the provider connection before the call is answered, with a free request."""
        ...
