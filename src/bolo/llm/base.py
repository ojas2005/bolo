from collections.abc import AsyncIterator, Sequence
from typing import Any, Literal, Protocol, TypedDict


class ChatTurn(TypedDict):
    role: Literal["user", "assistant"]
    content: str


class LlmRefusal(Exception):
    """The model declined to answer; the pipeline should speak a fallback line."""


MAX_TOOL_ROUNDS = 6  # a turn needing more than this is a loop, not an order


class ToolLoopError(Exception):
    """The model kept calling tools without finishing the reply."""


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
    ) -> AsyncIterator[str]: ...
