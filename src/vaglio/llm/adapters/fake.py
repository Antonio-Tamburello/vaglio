"""A provider that needs no network: same input, same output, every time.

Used by unit tests, by the CI evaluation and by anyone who wants to try Vaglio
without a model. Its answers are not meant to be good, only predictable.
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Sequence

from vaglio.llm.adapters._common import build_stats, stopwatch
from vaglio.llm.pricing import FREE
from vaglio.llm.types import Embeddings, EmbedKind, Generation, Message, Usage

FAKE_DIMENSIONS = 32


def _tokens(text: str) -> int:
    return len(text.split())


def fake_vector(text: str, dimensions: int = FAKE_DIMENSIONS) -> list[float]:
    """A deterministic unit vector derived from the text's hash. Equal texts, equal vectors."""
    values: list[float] = []
    counter = 0
    while len(values) < dimensions:
        digest = hashlib.sha256(f"{counter}:{text}".encode()).digest()
        values.extend(v / 2**31 for v in struct.unpack("<8i", digest))
        counter += 1
    values = values[:dimensions]
    norm = math.sqrt(sum(v * v for v in values)) or 1.0
    return [v / norm for v in values]


class FakeGenerator:
    provider = "fake"

    def __init__(self, model: str = "fake-generator") -> None:
        self.model = model

    def generate(
        self, messages: Sequence[Message], *, max_tokens: int = 1024, temperature: float = 0.0
    ) -> Generation:
        with stopwatch() as watch:
            last_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
            words = f"Fake answer to: {last_user}".split()[:max_tokens]
            text = " ".join(words)
        usage = Usage(
            input_tokens=sum(_tokens(m.content) for m in messages), output_tokens=len(words)
        )
        stats = build_stats(
            provider=self.provider,
            model=self.model,
            usage=usage,
            latency_ms=watch.elapsed_ms,
            price=FREE,
        )
        return Generation(text=text, stats=stats)


class FakeEmbedder:
    provider = "fake"

    def __init__(self, model: str = "fake-embedder", dimensions: int = FAKE_DIMENSIONS) -> None:
        self.model = model
        self.dimensions = dimensions

    def embed(self, texts: Sequence[str], *, kind: EmbedKind) -> Embeddings:
        with stopwatch() as watch:
            # `kind` is ignored: the same text gives the same vector, which keeps tests readable.
            vectors = [fake_vector(t, self.dimensions) for t in texts]
        usage = Usage(input_tokens=sum(_tokens(t) for t in texts), output_tokens=0)
        stats = build_stats(
            provider=self.provider,
            model=self.model,
            usage=usage,
            latency_ms=watch.elapsed_ms,
            price=FREE,
        )
        return Embeddings(vectors=vectors, stats=stats)
