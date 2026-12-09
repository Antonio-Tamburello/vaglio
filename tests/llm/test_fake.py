"""The fake provider: deterministic, offline, and honest about its stats."""

import math

from vaglio.llm.adapters.fake import FakeEmbedder, FakeGenerator
from vaglio.llm.types import EmbedKind, Message


def test_same_conversation_gives_the_same_answer() -> None:
    generator = FakeGenerator()
    conversation = [Message("system", "Be brief."), Message("user", "What is Vaglio?")]

    first = generator.generate(conversation)
    second = generator.generate(conversation)

    assert first.text == second.text
    assert "What is Vaglio?" in first.text


def test_answers_respect_max_tokens() -> None:
    result = FakeGenerator().generate([Message("user", "one two three four five")], max_tokens=3)

    assert len(result.text.split()) == 3
    assert result.stats.usage.output_tokens == 3


def test_fake_calls_are_free_and_timed() -> None:
    stats = FakeGenerator().generate([Message("user", "hi")]).stats

    assert stats.provider == "fake"
    assert stats.cost_usd == 0.0
    assert stats.latency_ms >= 0


def test_vectors_are_deterministic_unit_vectors_one_per_text() -> None:
    embedder = FakeEmbedder(dimensions=16)

    result = embedder.embed(["alpha", "beta", "alpha"], kind=EmbedKind.DOCUMENT)

    assert len(result.vectors) == 3
    assert result.vectors[0] == result.vectors[2]
    assert result.vectors[0] != result.vectors[1]
    for vector in result.vectors:
        assert len(vector) == 16
        assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0)


def test_documents_and_queries_with_the_same_text_match() -> None:
    embedder = FakeEmbedder()

    document = embedder.embed(["refund policy"], kind=EmbedKind.DOCUMENT).vectors[0]
    query = embedder.embed(["refund policy"], kind=EmbedKind.QUERY).vectors[0]

    assert document == query
