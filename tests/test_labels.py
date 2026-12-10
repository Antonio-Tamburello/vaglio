"""Human labels: which fields an answer needs, validation, and the file on disk."""

from pathlib import Path

import pytest

from vaglio.labels import Label, check, fields_for, load_labels, missing, progress, save_labels
from vaglio.runs import RecordedAnswer

ANSWER = RecordedAnswer("q01", "Yes [1].", False, ["en:art1:1"], cited=[1])
REFUSAL = RecordedAnswer("q02", "The documents do not contain the answer.", True, ["en:rct1"])


def test_an_answer_needs_correct_and_supported_a_refusal_only_refusal_ok() -> None:
    assert fields_for(ANSWER) == ("correct", "supported")
    assert fields_for(REFUSAL) == ("refusal_ok",)


def test_missing_lists_what_is_still_empty() -> None:
    assert missing(None, ANSWER) == ["correct", "supported"]
    assert missing(Label("q01", correct="partial"), ANSWER) == ["supported"]
    assert missing(Label("q02", refusal_ok="no"), REFUSAL) == []


def test_with_value_accepts_only_allowed_values() -> None:
    assert Label("q01").with_value("correct", "partial").correct == "partial"
    with pytest.raises(ValueError, match="supported must be one of yes, no"):
        Label("q01").with_value("supported", "partial")


def test_check_rejects_fields_that_do_not_apply() -> None:
    check(Label("q01", correct="yes", supported="no"), ANSWER)

    with pytest.raises(ValueError, match="refusal_ok does not apply to an answer"):
        check(Label("q01", correct="yes", refusal_ok="yes"), ANSWER)
    with pytest.raises(ValueError, match="correct does not apply to a refusal"):
        check(Label("q02", correct="no"), REFUSAL)


def test_save_and_load_round_trip_sorted_by_question() -> None:
    path = Path("runs/r/labels-human.jsonl")
    labels = {
        "q02": Label("q02", refusal_ok="no", note="the GDPR answers it"),
        "q01": Label("q01", correct="yes", supported="yes"),
    }

    save_labels(path, labels)

    assert load_labels(path) == labels
    assert path.read_text(encoding="utf-8").splitlines()[0].startswith('{"question_id": "q01"')


def test_load_labels_without_a_file_is_empty() -> None:
    assert load_labels(Path("nothing.jsonl")) == {}


def test_load_labels_names_the_line_of_a_bad_value() -> None:
    path = Path("labels.jsonl")
    path.write_text('{"question_id": "q01", "correct": "maybe"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match=r"labels\.jsonl:1: correct must be one of"):
        load_labels(path)


def test_progress_counts_fully_labelled_answers() -> None:
    labels = {"q01": Label("q01", correct="yes"), "q02": Label("q02", refusal_ok="yes")}

    assert progress(labels, [ANSWER, REFUSAL]) == (1, 2)
