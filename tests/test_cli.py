"""The command line, end to end, offline: local XHTML, BM25 and the fake model."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from vaglio import corpus
from vaglio.cli import app

runner = CliRunner()


@pytest.fixture
def ingested(mini_xhtml: bytes) -> None:
    """A downloaded copy is already in data/raw, so `ingest` needs no network."""
    raw = Path("data/raw")
    raw.mkdir(parents=True)
    (raw / "gdpr-en.html").write_bytes(mini_xhtml)
    result = runner.invoke(app, ["ingest", "--lang", "en"])
    assert result.exit_code == 0, result.output


def test_ingest_writes_the_corpus_and_reports_counts(ingested: None) -> None:
    chunks = corpus.load(Path("corpus/gdpr-en.jsonl"))

    assert len(chunks) == 5


def test_search_shows_the_best_chunk(ingested: None) -> None:
    result = runner.invoke(app, ["search", "refuse visitors storm", "-r", "bm25", "-k", "2"])

    assert result.exit_code == 0, result.output
    assert "Article 1(2)" in result.output


def test_ask_with_the_fake_model_prints_an_answer_and_its_cost(ingested: None) -> None:
    result = runner.invoke(app, ["ask", "refuse visitors?", "-m", "fake", "-r", "bm25"])

    assert result.exit_code == 0, result.output
    assert "Fake answer" in result.output
    assert "$0.00000" in result.output


def test_ask_before_ingest_says_what_to_run() -> None:
    result = runner.invoke(app, ["ask", "anything", "-m", "fake", "-r", "bm25"])

    assert result.exit_code == 1
    assert "vaglio ingest" in result.output


def test_a_wrong_model_spec_is_a_clear_error(ingested: None) -> None:
    result = runner.invoke(app, ["ask", "lamp", "-m", "ollama", "-r", "bm25"])

    assert result.exit_code == 1
    assert "ollama:<model>" in result.output
