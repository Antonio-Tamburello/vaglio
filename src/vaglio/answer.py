"""From a question to an answer with citations, or to an honest "not in the documents".

    retrieve k chunks -> number them [1]..[k] -> prompt (prompts/answer-v1.md)
    -> model -> parse citations -> Answer

The prompt is a versioned file, like in BillMeter: changing how Vaglio answers means
writing `answer-v2.md`, never editing v1, so old results stay reproducible.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

from vaglio.corpus import Lang
from vaglio.llm import CallStats, Generator, Message
from vaglio.retrieval import Hit, Retriever

REFUSAL_MARKER = "NOT_IN_DOCUMENTS"
REFUSAL_TEXT: dict[str, str] = {
    "en": "The documents do not contain the answer to this question.",
    "it": "I documenti non contengono la risposta a questa domanda.",
}
LANGUAGE_NAME: dict[str, str] = {"en": "English", "it": "Italian"}
_CITATION = re.compile(r"\[(\d+)\]")


@dataclass(frozen=True, slots=True)
class Answer:
    question: str
    text: str  # what the user reads; the refusal text when `refused`
    refused: bool
    hits: list[Hit]  # the excerpts the model saw, in the order it saw them
    cited: list[int] = field(default_factory=list[int])  # excerpt numbers it cited, 1-based
    invalid_citations: list[int] = field(default_factory=list[int])  # [7] when only 5 exist
    prompt_version: str = "v1"
    stats: CallStats | None = None

    @property
    def cited_labels(self) -> list[str]:
        """ "Article 17(1)"... for the excerpts the model actually cited."""
        return [self.hits[n - 1].chunk.label for n in self.cited]


def load_prompt(version: str = "v1", folder: Path | None = None, *, kind: str = "answer") -> str:
    """The prompt template `<kind>-<version>.md`, e.g. `answer-v1.md` or `judge-naive-v1.md`.

    Looked up, in order: `folder` if given; `prompts/` in the current folder; `prompts/`
    of the source checkout this module comes from; the copy inside the installed wheel.
    """
    name = f"{kind}-{version}.md"
    checkout = Path(__file__).resolve().parents[2] / "prompts"
    candidates = [*([folder] if folder else []), Path("prompts"), checkout]
    for candidate in (c / name for c in candidates):
        if candidate.exists():
            return candidate.read_text(encoding="utf-8")
    shipped = resources.files("vaglio").joinpath("prompts", name)
    if shipped.is_file():
        return shipped.read_text(encoding="utf-8")
    raise FileNotFoundError(f"prompt {name} not found in prompts/")


def format_excerpts(hits: list[Hit]) -> str:
    return "\n\n".join(
        f"[{n}] {hit.chunk.label}\n{hit.chunk.text}" for n, hit in enumerate(hits, start=1)
    )


def build_prompt(
    question: str, hits: list[Hit], lang: Lang, *, template: str, max_sentences: int = 5
) -> str:
    # str.replace instead of str.format: an excerpt containing "{" or "}" would make
    # str.format() fail, while replace() only touches our four placeholders.
    return (
        template.replace("{language}", LANGUAGE_NAME[lang])
        .replace("{max_sentences}", str(max_sentences))
        .replace("{excerpts}", format_excerpts(hits))
        .replace("{question}", question.strip())
    )


def parse_citations(text: str, available: int) -> tuple[list[int], list[int]]:
    """Excerpt numbers cited in `text`, in order of first appearance, valid and invalid."""
    valid: list[int] = []
    invalid: list[int] = []
    for match in _CITATION.finditer(text):
        n = int(match.group(1))
        bucket = valid if 1 <= n <= available else invalid
        if n not in bucket:
            bucket.append(n)
    return valid, invalid


def answer_question(
    question: str,
    *,
    retriever: Retriever,
    generator: Generator,
    lang: Lang,
    k: int = 5,
    prompt_version: str = "v1",
    template: str | None = None,
    max_tokens: int = 600,
) -> Answer:
    hits = retriever.search(question, k)
    if not hits:
        # Nothing matched at all: no point paying for a model call.
        return Answer(
            question=question,
            text=REFUSAL_TEXT[lang],
            refused=True,
            hits=[],
            prompt_version=prompt_version,
        )
    prompt = build_prompt(question, hits, lang, template=template or load_prompt(prompt_version))
    generation = generator.generate([Message("user", prompt)], max_tokens=max_tokens)
    raw = generation.text.strip()
    if raw.startswith(REFUSAL_MARKER):
        return Answer(
            question=question,
            text=REFUSAL_TEXT[lang],
            refused=True,
            hits=hits,
            prompt_version=prompt_version,
            stats=generation.stats,
        )
    cited, invalid = parse_citations(raw, len(hits))
    return Answer(
        question=question,
        text=raw,
        refused=False,
        hits=hits,
        cited=cited,
        invalid_citations=invalid,
        prompt_version=prompt_version,
        stats=generation.stats,
    )
