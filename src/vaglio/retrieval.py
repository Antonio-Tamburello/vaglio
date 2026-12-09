"""Finding the chunks that answer a question: BM25, embeddings, or both.

The RAG in Vaglio is a test bench, not the product: it only needs to produce answers
of varying quality for the judges to grade. So retrieval is small and readable:

- `BM25Retriever`: classic keyword search, the algorithm behind most search engines.
  No model, no network, deterministic.
- `DenseRetriever`: embeddings + cosine similarity. Finds paraphrases that share no
  words with the question. Vectors are cached on disk, computed once per model.
- `HybridRetriever`: both, merged with Reciprocal Rank Fusion (RRF).

All three return `Hit`s and share one interface, so the rest of the code does not
care which one is in use.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from vaglio.corpus import Chunk
from vaglio.llm import Embedder, EmbedKind


@dataclass(frozen=True, slots=True)
class Hit:
    chunk: Chunk
    score: float  # higher is better; scales differ between retrievers
    rank: int  # 1 = best


class Retriever(Protocol):
    @property
    def name(self) -> str: ...

    def search(self, query: str, k: int = 5) -> list[Hit]: ...


# --------------------------------------------------------------------- BM25 ----

# Words so common they say nothing about the topic. Small on purpose: legal text is
# precise, and removing too much hurts more than it helps. Italian without accents,
# because `tokenize` removes accents before comparing ("può" -> "puo").
STOPWORDS_EN = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "may",
        "my",
        "of",
        "on",
        "or",
        "shall",
        "that",
        "the",
        "their",
        "there",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "would",
    }
)
STOPWORDS_IT = frozenset(
    {
        "a",
        "ad",
        "al",
        "alla",
        "alle",
        "anche",
        "che",
        "chi",
        "come",
        "con",
        "cui",
        "da",
        "dal",
        "dalla",
        "dei",
        "del",
        "della",
        "delle",
        "deve",
        "di",
        "e",
        "gli",
        "ha",
        "hanno",
        "i",
        "il",
        "in",
        "la",
        "le",
        "lo",
        "loro",
        "ma",
        "mi",
        "ne",
        "nei",
        "nel",
        "nella",
        "non",
        "o",
        "per",
        "posso",
        "puo",
        "quale",
        "quali",
        "quando",
        "se",
        "si",
        "sono",
        "su",
        "sua",
        "suo",
        "un",
        "una",
        "uno",
    }
)
STOPWORDS = STOPWORDS_EN | STOPWORDS_IT
_WORD = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    """Lowercase words without accents or stopwords: "Può" and "puo" are the same word."""
    folded = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(ch for ch in folded if not unicodedata.combining(ch))
    return [w for w in _WORD.findall(plain) if w not in STOPWORDS and len(w) > 1]


def _document(chunk: Chunk) -> str:
    """What the index sees: the article title helps a lot ("Right to erasure")."""
    return f"{chunk.title}\n{chunk.text}" if chunk.title else chunk.text


class BM25Retriever:
    """Okapi BM25 over the chunks, built in memory in a few milliseconds.

    score(q, d) = sum over query words w of
        idf(w) * tf(w, d) * (k1 + 1) / (tf(w, d) + k1 * (1 - b + b * len(d) / avg_len))

    - idf: rare words count more ("erasure" beats "data" in the GDPR);
    - tf saturates: the 10th repetition of a word adds little (k1);
    - long chunks are penalised a little, or they would win just by being long (b).
    """

    name = "bm25"

    def __init__(self, chunks: Sequence[Chunk], *, k1: float = 1.2, b: float = 0.75) -> None:
        self._chunks = list(chunks)
        self._k1, self._b = k1, b
        self._docs = [Counter(tokenize(_document(c))) for c in self._chunks]
        self._lengths = [sum(d.values()) for d in self._docs]
        self._avg_length = (sum(self._lengths) / len(self._lengths)) if self._lengths else 0.0
        frequency: Counter[str] = Counter()
        for doc in self._docs:
            frequency.update(doc.keys())
        total = len(self._docs)
        # The "+1" variant of idf: never negative, even for a word in most documents.
        self._idf = {w: math.log(1 + (total - n + 0.5) / (n + 0.5)) for w, n in frequency.items()}

    def scores(self, query: str) -> list[float]:
        words = tokenize(query)
        result: list[float] = []
        for doc, length in zip(self._docs, self._lengths, strict=True):
            score = 0.0
            for word in words:
                tf = doc.get(word, 0)
                if tf == 0:
                    continue
                norm = self._k1 * (1 - self._b + self._b * length / (self._avg_length or 1))
                score += self._idf[word] * tf * (self._k1 + 1) / (tf + norm)
            result.append(score)
        return result

    def search(self, query: str, k: int = 5) -> list[Hit]:
        return _top(self._chunks, self.scores(query), k)


def _top(chunks: Sequence[Chunk], scores: Sequence[float], k: int) -> list[Hit]:
    """The k best chunks, best first. Ties keep corpus order, so results are repeatable."""
    order = sorted(range(len(chunks)), key=lambda i: (-scores[i], i))
    best = [i for i in order if scores[i] > 0][:k]
    return [Hit(chunk=chunks[i], score=scores[i], rank=r) for r, i in enumerate(best, start=1)]


# -------------------------------------------------------------------- dense ----


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def corpus_fingerprint(chunks: Sequence[Chunk]) -> str:
    """Changes whenever any chunk changes: an old vector cache is then rebuilt."""
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk.id.encode())
        digest.update(_document(chunk).encode())
    return digest.hexdigest()[:16]


class DenseRetriever:
    """Cosine similarity between the question's embedding and each chunk's embedding.

    Embedding ~600 chunks takes a minute with a local model, so vectors are saved in
    `cache_dir` and reused while the corpus and the model stay the same.
    """

    name = "dense"

    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedder: Embedder,
        cache_dir: Path | None = None,
        *,
        batch_size: int = 32,
    ) -> None:
        self._chunks = list(chunks)
        self._embedder = embedder
        self._vectors = self._load_or_build(cache_dir, batch_size)

    def _cache_file(self, cache_dir: Path) -> Path:
        model = re.sub(r"[^\w.-]+", "_", f"{self._embedder.provider}-{self._embedder.model}")
        lang = self._chunks[0].lang if self._chunks else "xx"
        return cache_dir / f"vectors-{lang}-{model}.json"

    def _load_or_build(self, cache_dir: Path | None, batch_size: int) -> list[list[float]]:
        fingerprint = corpus_fingerprint(self._chunks)
        cache = self._cache_file(cache_dir) if cache_dir else None
        if cache and cache.exists():
            saved = json.loads(cache.read_text(encoding="utf-8"))
            if saved.get("fingerprint") == fingerprint:
                vectors: list[list[float]] = saved["vectors"]
                return vectors
        vectors = []
        texts = [_document(c) for c in self._chunks]
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            vectors.extend(self._embedder.embed(batch, kind=EmbedKind.DOCUMENT).vectors)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            payload = {"fingerprint": fingerprint, "vectors": vectors}
            cache.write_text(json.dumps(payload), encoding="utf-8")
        return vectors

    def search(self, query: str, k: int = 5) -> list[Hit]:
        query_vector = self._embedder.embed([query], kind=EmbedKind.QUERY).vectors[0]
        scores = [_cosine(query_vector, v) for v in self._vectors]
        return _top(self._chunks, scores, k)


# ------------------------------------------------------------------- hybrid ----


class HybridRetriever:
    """BM25 and dense results merged with Reciprocal Rank Fusion.

    RRF uses ranks, not scores, because BM25 scores (0-20) and cosines (0-1) are not
    comparable: score(chunk) = sum over retrievers of 1 / (rrf_k + rank). A chunk that
    is good for both rises to the top; rrf_k = 60 is the value from the original paper.
    """

    name = "hybrid"

    def __init__(self, retrievers: Sequence[Retriever], *, depth: int = 30, rrf_k: int = 60):
        self._retrievers = list(retrievers)
        self._depth, self._rrf_k = depth, rrf_k

    def search(self, query: str, k: int = 5) -> list[Hit]:
        fused: dict[str, float] = {}
        chunks: dict[str, Chunk] = {}
        first_seen: dict[str, int] = {}
        for retriever in self._retrievers:
            for hit in retriever.search(query, self._depth):
                fused[hit.chunk.id] = fused.get(hit.chunk.id, 0.0) + 1 / (self._rrf_k + hit.rank)
                chunks[hit.chunk.id] = hit.chunk
                first_seen.setdefault(hit.chunk.id, len(first_seen))
        order = sorted(fused, key=lambda cid: (-fused[cid], first_seen[cid]))[:k]
        return [Hit(chunk=chunks[c], score=fused[c], rank=r) for r, c in enumerate(order, 1)]
