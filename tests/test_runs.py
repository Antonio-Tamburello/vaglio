"""Frozen runs: transcripts from the terminal, the import check, and saving to disk."""

from pathlib import Path

import pytest

from vaglio.answer import Answer
from vaglio.corpus import Chunk
from vaglio.llm import CallStats, Usage
from vaglio.questions import Question, SourceRef
from vaglio.retrieval import Hit
from vaglio.runs import (
    SOURCE_IMPORTED,
    RecordedAnswer,
    RunConfig,
    TranscriptEntry,
    TranscriptMismatchError,
    import_transcript,
    load_run,
    parse_transcript,
    record,
    save_run,
)

TRANSCRIPT = """\
some shell prompt before the first answer
=== May the keeper refuse visitors?
[1] Article 1(2)
[2] Recital 1

Yes, the keeper may refuse visitors during a storm, as the regulation
allows it [1].

sources: [1] Article 1(2)
ollama:qwen2.5vl:7b · 900 in / 20 out tokens · 4.5s · $0.00000

=== What are the keeper's duties?
[1] Article 1(1)
[2] Article 2

The duties are:

1. Keep the light on [1].
2. Log every ship that
passes [2].

=== What is the fine for parking in Rome?
[1] Recital 2
[2] Recital 1

The documents do not contain the answer to this question.

ollama:qwen2.5vl:7b · 800 in / 5 out tokens · 3.0s · $0.00000
"""


class FixedRetriever:
    """Returns the same chunks, in a fixed order, for every query."""

    name = "fixed"

    def __init__(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks

    def search(self, query: str, k: int = 5) -> list[Hit]:
        return [Hit(c, 1.0, n) for n, c in enumerate(self._chunks[:k], start=1)]


def _question(qid: str, text: str, kind: str = "single") -> Question:
    return Question(
        id=qid,
        type=kind,  # type: ignore[arg-type]
        split="dev",
        question=text,
        question_it=text,
        expected_en="",
        expected_it="",
        gold_sources=() if kind == "refuse" else (SourceRef(1, 2),),
    )


# ---------------------------------------------------------------- transcript ----


def test_parse_transcript_reads_each_block() -> None:
    first, second, third = parse_transcript(TRANSCRIPT)

    assert first == TranscriptEntry(
        question="May the keeper refuse visitors?",
        excerpt_labels=["Article 1(2)", "Recital 1"],
        text="Yes, the keeper may refuse visitors during a storm, as the regulation allows it [1].",
        model="ollama:qwen2.5vl:7b",
        input_tokens=900,
        output_tokens=20,
        latency_ms=4500,
    )
    assert second.model is None
    assert third.text == "The documents do not contain the answer to this question."


def test_parse_transcript_keeps_list_items_on_their_own_line() -> None:
    second = parse_transcript(TRANSCRIPT)[1]

    assert second.text == (
        "The duties are:\n1. Keep the light on [1].\n2. Log every ship that passes [2]."
    )


def test_parse_transcript_rejects_a_block_without_excerpts() -> None:
    with pytest.raises(ValueError, match="no excerpts"):
        parse_transcript("=== A question?\n\nAn answer.\n")


def test_parse_transcript_rejects_excerpts_out_of_order() -> None:
    with pytest.raises(ValueError, match="not numbered"):
        parse_transcript("=== A question?\n[1] Recital 1\n[3] Recital 2\n\nAn answer.\n")


# -------------------------------------------------------------------- import ----


@pytest.fixture
def ordered(mini_chunks: list[Chunk]) -> list[Chunk]:
    """Article 1(2) first, then Recital 1: what the first transcript block shows."""
    by_id = {c.id: c for c in mini_chunks}
    return [by_id["en:art1:1"], by_id["en:rct1"]]


def test_import_recovers_chunk_ids_and_citations(ordered: list[Chunk]) -> None:
    entries = parse_transcript(TRANSCRIPT)[:1]
    questions = [_question("q01", "May the keeper refuse visitors?")]

    (answer,) = import_transcript(entries, questions, FixedRetriever(ordered), k=2, lang="en")

    assert answer == RecordedAnswer(
        question_id="q01",
        text=entries[0].text,
        refused=False,
        excerpts=["en:art1:1", "en:rct1"],
        cited=[1],
        invalid_citations=[],
        input_tokens=900,
        output_tokens=20,
        latency_ms=4500,
    )


def test_import_marks_refusals_and_cites_nothing(mini_chunks: list[Chunk]) -> None:
    by_id = {c.id: c for c in mini_chunks}
    entries = parse_transcript(TRANSCRIPT)[2:]
    questions = [_question("q09", "What is the fine for parking in Rome?", "refuse")]
    retriever = FixedRetriever([by_id["en:rct2"], by_id["en:rct1"]])

    (answer,) = import_transcript(entries, questions, retriever, k=2, lang="en")

    assert answer.refused
    assert answer.cited == []


def test_import_stops_when_the_retriever_finds_other_excerpts(ordered: list[Chunk]) -> None:
    entries = parse_transcript(TRANSCRIPT)[:1]
    questions = [_question("q01", "May the keeper refuse visitors?")]
    reversed_order = FixedRetriever(list(reversed(ordered)))

    with pytest.raises(TranscriptMismatchError, match="q01: the transcript shows"):
        import_transcript(entries, questions, reversed_order, k=2, lang="en")


def test_import_rejects_a_question_not_in_the_set(ordered: list[Chunk]) -> None:
    entries = parse_transcript(TRANSCRIPT)[:1]

    with pytest.raises(ValueError, match="not in the question set"):
        import_transcript(entries, [], FixedRetriever(ordered), k=2, lang="en")


def test_import_rejects_the_same_question_twice(ordered: list[Chunk]) -> None:
    entries = parse_transcript(TRANSCRIPT)[:1] * 2
    questions = [_question("q01", "May the keeper refuse visitors?")]

    with pytest.raises(ValueError, match="q01 is answered twice"):
        import_transcript(entries, questions, FixedRetriever(ordered), k=2, lang="en")


def test_import_returns_answers_in_question_order(mini_chunks: list[Chunk]) -> None:
    by_id = {c.id: c for c in mini_chunks}
    entries = [
        TranscriptEntry("Second?", ["Recital 1"], "B [1]."),
        TranscriptEntry("First?", ["Recital 1"], "A [1]."),
    ]
    questions = [_question("q01", "First?"), _question("q02", "Second?")]
    retriever = FixedRetriever([by_id["en:rct1"]])

    answers = import_transcript(entries, questions, retriever, k=1, lang="en")

    assert [a.question_id for a in answers] == ["q01", "q02"]


# ------------------------------------------------------------------ on disk ----


def test_save_and_load_a_run_round_trip() -> None:
    config = RunConfig(
        name="baseline",
        model="fake",
        retriever="bm25",
        embedder=None,
        k=2,
        lang="en",
        prompt_version="v1",
        source=SOURCE_IMPORTED,
    )
    answers = [RecordedAnswer("q01", "Yes [1].", False, ["en:art1:1"], cited=[1])]

    count = save_run(Path("runs/baseline"), config, answers)

    assert count == 1
    assert load_run(Path("runs/baseline")) == (config, answers)


def test_load_run_without_a_run_says_where_it_looked() -> None:
    with pytest.raises(FileNotFoundError, match="no run at"):
        load_run(Path("runs/nothing"))


def test_record_keeps_ids_citations_and_cost(ordered: list[Chunk]) -> None:
    hits = [Hit(c, 1.0, n) for n, c in enumerate(ordered, start=1)]
    stats = CallStats("fake", "m", Usage(50, 7), 812.6, 0.0)
    answer = Answer("Q?", "Yes [1][9].", False, hits, cited=[1], invalid_citations=[9], stats=stats)

    assert record("q01", answer) == RecordedAnswer(
        "q01", "Yes [1][9].", False, ["en:art1:1", "en:rct1"], [1], [9], 50, 7, 813
    )
