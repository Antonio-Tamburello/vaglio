"""Answering: prompt building, citations, refusals."""

from collections.abc import Sequence

import pytest

from vaglio.answer import (
    REFUSAL_TEXT,
    answer_question,
    build_prompt,
    load_prompt,
    parse_citations,
)
from vaglio.corpus import Chunk
from vaglio.llm import Generation, Message
from vaglio.llm.adapters.fake import FakeGenerator
from vaglio.retrieval import BM25Retriever


class ScriptedGenerator(FakeGenerator):
    """Answers with a fixed text and remembers the prompt it received."""

    def __init__(self, reply: str) -> None:
        super().__init__()
        self.reply = reply
        self.prompts: list[str] = []

    def generate(
        self, messages: Sequence[Message], *, max_tokens: int = 1024, temperature: float = 0.0
    ) -> Generation:
        self.prompts.append(messages[-1].content)
        result = super().generate(messages, max_tokens=max_tokens)
        return Generation(text=self.reply, stats=result.stats)


QUESTION = "When can the keeper refuse visitors?"


def test_citations_are_read_in_order_without_duplicates() -> None:
    assert parse_citations("Yes [2]. Also [1][2] and [7].", available=3) == ([2, 1], [7])


def test_the_prompt_contains_numbered_excerpts_language_and_question(
    mini_chunks: list[Chunk],
) -> None:
    hits = BM25Retriever(mini_chunks).search(QUESTION, k=2)

    prompt = build_prompt(QUESTION, hits, "it", template=load_prompt("v1"))

    assert "[1] Article 1(2)" in prompt
    assert "Italian" in prompt
    assert prompt.rstrip().endswith(QUESTION)
    assert "{excerpts}" not in prompt


def test_braces_inside_excerpts_do_not_break_the_prompt(mini_chunks: list[Chunk]) -> None:
    odd = Chunk(id="en:rct9", lang="en", kind="recital", number=9, title="", text="a {weird} text")
    hits = BM25Retriever([odd]).search("weird", k=1)

    assert "a {weird} text" in build_prompt("weird?", hits, "en", template=load_prompt("v1"))


def test_an_answer_keeps_its_citations_and_sources(mini_chunks: list[Chunk]) -> None:
    generator = ScriptedGenerator("During a storm with high waves [1].")

    answer = answer_question(
        QUESTION, retriever=BM25Retriever(mini_chunks), generator=generator, lang="en", k=3
    )

    assert not answer.refused
    assert answer.cited == [1]
    assert answer.cited_labels == ["Article 1(2)"]
    assert answer.stats is not None
    assert len(generator.prompts) == 1


def test_the_refusal_marker_becomes_a_readable_refusal(mini_chunks: list[Chunk]) -> None:
    generator = ScriptedGenerator("NOT_IN_DOCUMENTS")

    answer = answer_question(
        QUESTION, retriever=BM25Retriever(mini_chunks), generator=generator, lang="it"
    )

    assert answer.refused
    assert answer.text == REFUSAL_TEXT["it"]
    assert answer.cited == []


def test_no_retrieved_excerpt_means_refusal_without_paying_a_model(
    mini_chunks: list[Chunk],
) -> None:
    generator = ScriptedGenerator("should never be called")

    answer = answer_question(
        "quantum chromodynamics",
        retriever=BM25Retriever(mini_chunks),
        generator=generator,
        lang="en",
    )

    assert answer.refused
    assert generator.prompts == []


def test_citations_to_missing_excerpts_are_reported(mini_chunks: list[Chunk]) -> None:
    generator = ScriptedGenerator("Clean it daily [1], see also [9].")

    answer = answer_question(
        "clean the lamp",
        retriever=BM25Retriever(mini_chunks),
        generator=generator,
        lang="en",
        k=2,
    )

    assert answer.invalid_citations == [9]


def test_an_unknown_prompt_version_is_a_clear_error() -> None:
    with pytest.raises(FileNotFoundError, match=r"answer-v99\.md"):
        load_prompt("v99")
