"""BM25, dense and hybrid retrieval on the tiny corpus."""

from collections.abc import Sequence
from pathlib import Path

from vaglio.corpus import Chunk
from vaglio.llm import Embeddings, EmbedKind
from vaglio.llm.adapters.fake import FakeEmbedder
from vaglio.retrieval import (
    BM25Retriever,
    DenseRetriever,
    Hit,
    HybridRetriever,
    corpus_fingerprint,
    tokenize,
)


class CountingEmbedder(FakeEmbedder):
    """The fake embedder, counting how many texts it was asked to embed."""

    def __init__(self) -> None:
        super().__init__()
        self.embedded = 0

    def embed(self, texts: Sequence[str], *, kind: EmbedKind) -> Embeddings:
        self.embedded += len(texts)
        return super().embed(texts, kind=kind)


class FixedRetriever:
    """Returns the given chunk ids in the given order."""

    def __init__(self, name: str, chunks: list[Chunk], ids: list[str]) -> None:
        self.name = name
        lookup = {c.id: c for c in chunks}
        self._hits = [Hit(chunk=lookup[i], score=1.0, rank=r) for r, i in enumerate(ids, 1)]

    def search(self, query: str, k: int = 5) -> list[Hit]:
        return self._hits[:k]


def test_tokenize_removes_accents_case_and_stopwords() -> None:
    assert tokenize("Può il Titolare CANCELLARE i dati?") == ["titolare", "cancellare", "dati"]


def test_bm25_finds_the_chunk_that_answers(mini_chunks: list[Chunk]) -> None:
    hits = BM25Retriever(mini_chunks).search("When can the keeper refuse visitors?", k=3)

    assert hits[0].chunk.id == "en:art1:1"
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))


def test_bm25_uses_article_titles(mini_chunks: list[Chunk]) -> None:
    hits = BM25Retriever(mini_chunks).search("definitions", k=1)

    assert hits[0].chunk.id == "en:art2:0"


def test_bm25_returns_nothing_when_no_word_matches(mini_chunks: list[Chunk]) -> None:
    assert BM25Retriever(mini_chunks).search("quantum chromodynamics") == []


def test_bm25_is_deterministic(mini_chunks: list[Chunk]) -> None:
    retriever = BM25Retriever(mini_chunks)

    first = [h.chunk.id for h in retriever.search("keeper lamp storm", k=5)]
    second = [h.chunk.id for h in retriever.search("keeper lamp storm", k=5)]

    assert first == second


def test_dense_finds_an_identical_text(mini_chunks: list[Chunk]) -> None:
    target = mini_chunks[3]
    query = f"{target.title}\n{target.text}"  # what the index embedded for that chunk

    hits = DenseRetriever(mini_chunks, FakeEmbedder()).search(query, k=1)

    assert hits[0].chunk.id == target.id
    assert abs(hits[0].score - 1.0) < 1e-9


def test_dense_vectors_are_cached_and_reused(mini_chunks: list[Chunk], tmp_path: Path) -> None:
    first = CountingEmbedder()
    DenseRetriever(mini_chunks, first, tmp_path)
    second = CountingEmbedder()
    DenseRetriever(mini_chunks, second, tmp_path)

    assert first.embedded == len(mini_chunks)
    assert second.embedded == 0


def test_a_changed_corpus_rebuilds_the_cache(mini_chunks: list[Chunk], tmp_path: Path) -> None:
    DenseRetriever(mini_chunks, CountingEmbedder(), tmp_path)
    edited = Chunk(
        id="en:art2:0",
        lang="en",
        kind="article",
        number=2,
        title="Definitions",
        text="A different text",
    )
    changed = [*mini_chunks[:-1], edited]
    embedder = CountingEmbedder()

    DenseRetriever(changed, embedder, tmp_path)

    assert corpus_fingerprint(changed) != corpus_fingerprint(mini_chunks)
    assert embedder.embedded == len(changed)


def test_hybrid_puts_first_what_both_retrievers_like(mini_chunks: list[Chunk]) -> None:
    a = FixedRetriever("a", mini_chunks, ["en:rct1", "en:art1:1", "en:art2:0"])
    b = FixedRetriever("b", mini_chunks, ["en:rct2", "en:art1:1", "en:art1:0"])

    hits = HybridRetriever([a, b]).search("anything", k=3)

    assert hits[0].chunk.id == "en:art1:1"
    assert len(hits) == 3
