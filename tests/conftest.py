"""Shared fixtures: an isolated working folder and a tiny corpus in the EUR-Lex layout."""

import os
from pathlib import Path

import pytest

from vaglio import corpus
from vaglio.corpus import Chunk

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def _no_local_configuration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Tests never see the developer's `.env` or VAGLIO_* shell variables."""
    monkeypatch.chdir(tmp_path)
    for name in list(os.environ):
        if name.startswith("VAGLIO_"):
            monkeypatch.delenv(name)


@pytest.fixture
def mini_xhtml() -> bytes:
    """An invented two-article regulation, laid out like the real EUR-Lex XHTML."""
    return (FIXTURES / "mini-eurlex.xhtml").read_bytes()


@pytest.fixture
def mini_chunks(mini_xhtml: bytes) -> list[Chunk]:
    return corpus.parse(mini_xhtml, "en")
