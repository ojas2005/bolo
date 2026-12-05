from collections.abc import AsyncIterator, Sequence
from typing import Literal, Protocol, TypedDict


class ChatTurn(TypedDict):
    role: Literal["user", "assistant"]
    content: str


class LlmRefusal(Exception):
    """The model declined to answer; the pipeline should speak a fallback line."""


class LlmProvider(Protocol):
    """Streams reply text as it is generated.

    Cancellation contract: cancelling the task that iterates `stream` must close the
    upstream request promptly, so providers wrap the request in `async with`.
    """

    def stream(self, system: str, history: Sequence[ChatTurn]) -> AsyncIterator[str]: ...
