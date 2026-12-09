"""Parsing EUR-Lex XHTML into chunks a person can cite."""

from pathlib import Path

import pytest

from vaglio import corpus
from vaglio.corpus import Chunk


def by_id(chunks: list[Chunk]) -> dict[str, Chunk]:
    return {c.id: c for c in chunks}


def test_recitals_and_articles_are_both_found(mini_chunks: list[Chunk]) -> None:
    kinds = [(c.kind, c.number) for c in mini_chunks]

    assert kinds == [("recital", 1), ("recital", 2), ("article", 1), ("article", 1), ("article", 2)]


def test_a_recital_keeps_its_number_and_text(mini_chunks: list[Chunk]) -> None:
    recital = by_id(mini_chunks)["en:rct1"]

    assert recital.text == "(1) Lighthouses guide ships safely along the coast."
    assert recital.label == "Recital 1"


def test_each_numbered_paragraph_starts_a_new_chunk(mini_chunks: list[Chunk]) -> None:
    chunks = by_id(mini_chunks)

    assert chunks["en:art1:0"].paragraphs == [1]
    assert chunks["en:art1:1"].paragraphs == [2]
    assert chunks["en:art1:0"].label == "Article 1(1)"
    assert chunks["en:art1:0"].title == "Lamp maintenance"


def test_table_points_become_readable_lines(mini_chunks: list[Chunk]) -> None:
    text = by_id(mini_chunks)["en:art1:1"].text

    assert text.splitlines() == [
        "2. The keeper may refuse visitors during a storm:",
        "(a) when the waves exceed five metres;",
        "(b) when the lamp is being repaired.",
    ]


def test_footnotes_are_not_part_of_the_law(mini_chunks: list[Chunk]) -> None:
    definitions = by_id(mini_chunks)["en:art2:0"]

    assert "footnote" not in definitions.text
    assert definitions.paragraphs == []
    assert definitions.label == "Article 2"


def test_italian_labels_follow_italian_citation_style(mini_xhtml: bytes) -> None:
    chunks = by_id(corpus.parse(mini_xhtml, "it"))

    assert chunks["it:art1:1"].label == "Articolo 1, par. 2"
    assert chunks["it:rct2"].label == "Considerando 2"


def test_a_long_paragraph_is_split_and_keeps_its_number(
    mini_xhtml: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(corpus, "MAX_WORDS", 12)

    pieces = [c for c in corpus.parse(mini_xhtml, "en") if c.kind == "article" and c.number == 1]

    assert len(pieces) > 2
    assert all(c.paragraphs for c in pieces), "every piece still cites its paragraph"
    assert all(len(c.text.split()) <= 12 or "\n" not in c.text for c in pieces)


def test_save_and_load_give_back_the_same_chunks(mini_chunks: list[Chunk], tmp_path: Path) -> None:
    path = corpus.corpus_path(tmp_path, "en")

    written = corpus.save(mini_chunks, path)

    assert written == len(mini_chunks)
    assert corpus.load(path) == mini_chunks


def test_loading_a_missing_corpus_says_what_to_run(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="vaglio ingest"):
        corpus.load(tmp_path / "nothing.jsonl")
