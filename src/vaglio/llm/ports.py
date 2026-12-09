"""The two interfaces ("ports") the rest of Vaglio depends on.

Retrieval, answering and evaluation only ever see `Generator` and `Embedder`.
Which provider sits behind them is a configuration choice, so comparing two
providers is a matter of changing one setting and re-running the evaluation.

`Protocol` means structural typing: an adapter does not inherit from anything,
it just has these methods. pyright checks that it really does.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from vaglio.llm.types import Embeddings, EmbedKind, Generation, Message


class Generator(Protocol):
    """Writes text from a conversation."""

    @property
    def provider(self) -> str: ...

    @property
    def model(self) -> str: ...

    def generate(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> Generation:
        """Answer the conversation. Temperature 0 by default: runs should be repeatable.

        Raises `TransientLLMError` for failures worth retrying and `LLMError` otherwise.
        """
        ...


class Embedder(Protocol):
    """Turns texts into vectors for similarity search."""

    @property
    def provider(self) -> str: ...

    @property
    def model(self) -> str: ...

    def embed(self, texts: Sequence[str], *, kind: EmbedKind) -> Embeddings:
        """One vector per text, in the same order. `kind` says if they are documents or queries."""
        ...
