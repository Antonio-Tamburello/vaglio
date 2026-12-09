"""Data shared by every model provider.

Adapters translate each SDK's own objects into these types, so the rest of Vaglio
never sees a provider-specific class. Everything is immutable: a result is a
record of what happened, not something to edit later.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class Message:
    role: Role
    content: str


class EmbedKind(StrEnum):
    """What a text is for. Some embedding models encode documents and queries differently."""

    DOCUMENT = "document"
    QUERY = "query"


@dataclass(frozen=True, slots=True)
class Usage:
    """Tokens of one call. None means the provider did not report them."""

    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class CallStats:
    """What one model call cost: the numbers behind every latency and cost table."""

    provider: str
    model: str
    usage: Usage
    latency_ms: float
    cost_usd: float | None  # None: unknown (no price for this model), never a guess


@dataclass(frozen=True, slots=True)
class Generation:
    text: str
    stats: CallStats


@dataclass(frozen=True, slots=True)
class Embeddings:
    vectors: list[list[float]]  # one per input text, in the same order
    stats: CallStats


class LLMError(Exception):
    """A model call failed. The message says what to check; it never contains secrets."""


class TransientLLMError(LLMError):
    """A failure worth retrying: rate limit, timeout, overloaded or unreachable server."""


class ConfigurationError(LLMError):
    """The configuration cannot work, e.g. a missing key, model or optional package."""
