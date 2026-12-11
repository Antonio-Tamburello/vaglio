"""The golden questions: what Vaglio asks, what a good answer says, and where the law says it.

One JSON object per line in `questions/questions.jsonl`:

    {"id": "q21", "type": "single", "split": "dev", "question": "...", "question_it": "...",
     "expected_en": "...", "expected_it": "...", "gold_sources": ["Article 15(1)"]}

`question` is the English text, `question_it` the same question in Italian: the corpus has
both language versions of the GDPR, so every question can be asked in both.

- `type`: `single` (one article answers it), `multi` (a paraphrase or a case that needs
  reasoning over the text) or `refuse` (the documents do not contain the answer).
- `split`: `dev` questions may be looked at while writing and calibrating judges;
  `test` questions are only scored, never used to tune anything.
- `gold_sources`: where the answer is, as a person cites it ("Article 15(1)", "Article 16").
  Empty for `refuse` questions. Used to tell retrieval errors from generation errors.

The expected answers are the owner's reading of the GDPR, written for people, not lawyers.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast, get_args

from vaglio.corpus import Chunk, Lang

QuestionType = Literal["single", "multi", "refuse"]
Split = Literal["dev", "test"]

QUESTIONS_PATH = Path("questions/questions.jsonl")

_FIELDS = (
    "id",
    "type",
    "split",
    "question",
    "question_it",
    "expected_en",
    "expected_it",
    "gold_sources",
)
_SOURCE = re.compile(r"^Article (\d+)(?:\((\d+)\))?$")


@dataclass(frozen=True, slots=True)
class SourceRef:
    """A place in the regulation: a whole article, or one of its numbered paragraphs."""

    article: int
    paragraph: int | None = None

    @classmethod
    def parse(cls, text: str) -> SourceRef:
        """'Article 15(1)' -> SourceRef(15, 1); 'Article 16' -> SourceRef(16, None)."""
        match = _SOURCE.match(text.strip())
        if match is None:
            raise ValueError(f"not a source like 'Article 15(1)' or 'Article 16': {text!r}")
        paragraph = match.group(2)
        return cls(int(match.group(1)), int(paragraph) if paragraph else None)

    def matches(self, chunk: Chunk) -> bool:
        """True when the chunk is (part of) this article, and covers the paragraph if given."""
        if chunk.kind != "article" or chunk.number != self.article:
            return False
        return self.paragraph is None or self.paragraph in chunk.paragraphs


@dataclass(frozen=True, slots=True)
class Question:
    id: str
    type: QuestionType
    split: Split
    question: str
    question_it: str
    expected_en: str
    expected_it: str
    gold_sources: tuple[SourceRef, ...] = ()

    def text(self, lang: Lang) -> str:
        """The question in the language of the corpus it is asked against."""
        return self.question if lang == "en" else self.question_it

    def expected(self, lang: Lang) -> str:
        return self.expected_en if lang == "en" else self.expected_it

    def gold_chunks(self, chunks: Iterable[Chunk]) -> list[Chunk]:
        """The corpus chunks that hold the answer, in corpus order."""
        return [c for c in chunks if any(ref.matches(c) for ref in self.gold_sources)]


def _parse(raw: object, where: str) -> Question:
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: expected a JSON object")
    data = cast(dict[str, object], raw)
    missing = [name for name in _FIELDS if name not in data]
    if missing:
        raise ValueError(f"{where}: missing {', '.join(missing)}")
    texts = {name: data[name] for name in _FIELDS if name != "gold_sources"}
    for name, value in texts.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{where}: '{name}' must be a non-empty string")
    kind, split = cast(str, data["type"]), cast(str, data["split"])
    if kind not in get_args(QuestionType):
        raise ValueError(f"{where}: unknown type {kind!r}")
    if split not in get_args(Split):
        raise ValueError(f"{where}: unknown split {split!r}")
    sources = data["gold_sources"]
    if not isinstance(sources, list):
        raise ValueError(f"{where}: 'gold_sources' must be a list")
    refs = tuple(SourceRef.parse(str(s)) for s in cast(list[object], sources))
    if kind == "refuse" and refs:
        raise ValueError(f"{where}: a 'refuse' question has no gold sources")
    if kind != "refuse" and not refs:
        raise ValueError(f"{where}: a '{kind}' question needs at least one gold source")
    return Question(
        id=cast(str, data["id"]),
        type=cast(QuestionType, kind),
        split=cast(Split, split),
        question=cast(str, data["question"]),
        question_it=cast(str, data["question_it"]),
        expected_en=cast(str, data["expected_en"]),
        expected_it=cast(str, data["expected_it"]),
        gold_sources=refs,
    )


def load_questions(path: Path = QUESTIONS_PATH) -> list[Question]:
    """Read and validate the questions. Errors name the line, so they are easy to fix."""
    if not path.exists():
        raise FileNotFoundError(f"no questions at {path}")
    questions: list[Question] = []
    seen: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{path}:{number}"
        try:
            raw: object = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{where}: not valid JSON ({error.msg})") from error
        question = _parse(raw, where)
        if question.id in seen:
            raise ValueError(f"{where}: duplicate id {question.id!r}")
        seen.add(question.id)
        questions.append(question)
    return questions


def unresolved_sources(questions: Iterable[Question], chunks: list[Chunk]) -> list[str]:
    """Gold sources that point at nothing in the corpus: 'q22: Article 16(4)'."""
    problems: list[str] = []
    for question in questions:
        for ref in question.gold_sources:
            if not any(ref.matches(c) for c in chunks):
                where = f"Article {ref.article}" + (
                    f"({ref.paragraph})" if ref.paragraph is not None else ""
                )
                problems.append(f"{question.id}: {where}")
    return problems
