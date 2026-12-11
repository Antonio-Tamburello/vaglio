"""The golden questions: parsing, validation, gold sources, and the committed file itself."""

import json
from collections import Counter
from pathlib import Path

import pytest

from vaglio import corpus
from vaglio.corpus import Chunk
from vaglio.questions import Question, SourceRef, load_questions, unresolved_sources

REPO = Path(__file__).resolve().parents[1]


def _row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "id": "q01",
        "type": "single",
        "split": "dev",
        "question": "May the keeper refuse visitors?",
        "question_it": "Il guardiano può rifiutare i visitatori?",
        "expected_en": "Yes, during a storm.",
        "expected_it": "Sì, durante una tempesta.",
        "gold_sources": ["Article 1(2)"],
    }
    row.update(overrides)
    return row


def _write(rows: list[dict[str, object]]) -> Path:
    path = Path("questions.jsonl")
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


# ------------------------------------------------------------------ SourceRef ----


def test_source_ref_parses_article_and_paragraph() -> None:
    assert SourceRef.parse("Article 15(1)") == SourceRef(15, 1)
    assert SourceRef.parse("Article 16") == SourceRef(16, None)


@pytest.mark.parametrize("text", ["Art. 15(1)", "Recital 63", "Article 15(1)-(2)", ""])
def test_source_ref_rejects_other_shapes(text: str) -> None:
    with pytest.raises(ValueError, match="not a source"):
        SourceRef.parse(text)


def test_source_ref_matches_the_paragraph_or_the_whole_article(
    mini_chunks: list[Chunk],
) -> None:
    by_id = {c.id: c for c in mini_chunks}

    assert SourceRef(1, 2).matches(by_id["en:art1:1"])
    assert not SourceRef(1, 2).matches(by_id["en:art1:0"])
    assert SourceRef(1).matches(by_id["en:art1:0"])
    assert SourceRef(2).matches(by_id["en:art2:0"])
    assert not SourceRef(1).matches(by_id["en:rct1"])


# ----------------------------------------------------------------- loading ----


def test_load_questions_reads_every_field() -> None:
    path = _write([_row(), _row(id="q02", type="refuse", split="test", gold_sources=[])])

    first, second = load_questions(path)

    assert first == Question(
        id="q01",
        type="single",
        split="dev",
        question="May the keeper refuse visitors?",
        question_it="Il guardiano può rifiutare i visitatori?",
        expected_en="Yes, during a storm.",
        expected_it="Sì, durante una tempesta.",
        gold_sources=(SourceRef(1, 2),),
    )
    assert second.type == "refuse"
    assert second.gold_sources == ()


def test_text_and_expected_follow_the_language() -> None:
    (question,) = load_questions(_write([_row()]))

    assert question.text("it") == "Il guardiano può rifiutare i visitatori?"
    assert question.text("en") == "May the keeper refuse visitors?"
    assert question.expected("it") == "Sì, durante una tempesta."


def test_gold_chunks_returns_the_chunks_that_hold_the_answer(mini_chunks: list[Chunk]) -> None:
    (question,) = load_questions(_write([_row(gold_sources=["Article 1(2)", "Article 2"])]))

    assert [c.id for c in question.gold_chunks(mini_chunks)] == ["en:art1:1", "en:art2:0"]


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([_row(), _row()], "duplicate id 'q01'"),
        ([_row(split="train")], "unknown split 'train'"),
        ([_row(type="hard")], "unknown type 'hard'"),
        ([_row(type="refuse")], "has no gold sources"),
        ([_row(gold_sources=[])], "needs at least one gold source"),
        ([_row(question=" ")], "'question' must be a non-empty string"),
        ([{"id": "q01"}], "missing type"),
    ],
)
def test_load_questions_names_the_line_of_the_problem(
    rows: list[dict[str, object]], message: str
) -> None:
    path = _write(rows)

    with pytest.raises(ValueError, match=message) as error:
        load_questions(path)

    assert f"{path}:" in str(error.value)


def test_load_questions_rejects_broken_json() -> None:
    path = Path("questions.jsonl")
    path.write_text("{not json\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"questions\.jsonl:1: not valid JSON"):
        load_questions(path)


def test_load_questions_without_the_file_says_where_it_looked() -> None:
    with pytest.raises(FileNotFoundError, match=r"nowhere\.jsonl"):
        load_questions(Path("nowhere.jsonl"))


def test_unresolved_sources_lists_what_points_at_nothing(mini_chunks: list[Chunk]) -> None:
    questions = load_questions(_write([_row(gold_sources=["Article 1(2)", "Article 1(9)"])]))

    assert unresolved_sources(questions, mini_chunks) == ["q01: Article 1(9)"]


# ------------------------------------------------- the committed question set ----


@pytest.fixture(scope="module")
def committed() -> list[Question]:
    return load_questions(REPO / "questions" / "questions.jsonl")


def test_committed_questions_are_forty_split_in_half(committed: list[Question]) -> None:
    splits = Counter(q.split for q in committed)

    assert len(committed) == 40
    assert splits == {"dev": 20, "test": 20}


def test_committed_split_keeps_every_type_on_both_sides(committed: list[Question]) -> None:
    by_type = Counter((q.type, q.split) for q in committed)

    for kind in ("single", "multi", "refuse"):
        assert abs(by_type[(kind, "dev")] - by_type[(kind, "test")]) <= 1, kind


def test_committed_gold_sources_exist_in_the_english_corpus(committed: list[Question]) -> None:
    chunks = corpus.load(REPO / "corpus" / "gdpr-en.jsonl")

    assert unresolved_sources(committed, chunks) == []
