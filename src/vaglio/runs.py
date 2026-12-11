"""Runs: the answers one RAG configuration gave to the golden questions, frozen on disk.

    runs/<name>/run.json       how the answers were produced (model, retriever, prompt, k)
    runs/<name>/answers.jsonl  one answer per question

Human labels and judge verdicts refer to these exact answers. Generating again, even at
temperature 0, can change a word or a citation and silently invalidate the labels, so
answers are written once and then only read. Excerpts are stored as chunk ids: the corpus
is committed, and the text the model saw is `corpus[id]`.

A run can also be imported from terminal output of `vaglio ask --show-excerpts`
(`parse_transcript` + `import_transcript`): the answers that were labelled before
`vaglio generate` existed. The retriever is deterministic, so it is run again to recover
the chunk ids, and the import stops if it finds different excerpts than the transcript shows.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from vaglio.answer import REFUSAL_TEXT, Answer, parse_citations
from vaglio.corpus import Lang
from vaglio.questions import Question
from vaglio.retrieval import Retriever

RUNS_DIR = Path("runs")
SOURCE_GENERATED = "generated"
SOURCE_IMPORTED = "imported from terminal output"


@dataclass(frozen=True, slots=True)
class RunConfig:
    name: str
    model: str  # provider:model that wrote the answers
    retriever: str
    embedder: str | None
    k: int
    lang: Lang
    prompt_version: str
    source: str = SOURCE_GENERATED
    note: str = ""


@dataclass(frozen=True, slots=True)
class RecordedAnswer:
    question_id: str
    text: str  # what the user read; the refusal text when `refused`
    refused: bool
    excerpts: list[str]  # chunk ids, in the order the model saw them ([1] first)
    cited: list[int] = field(default_factory=list[int])  # 1-based excerpt numbers
    invalid_citations: list[int] = field(default_factory=list[int])
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: int | None = None


def record(question_id: str, answer: Answer) -> RecordedAnswer:
    """What to keep of a fresh `answer_question` result."""
    stats = answer.stats
    return RecordedAnswer(
        question_id=question_id,
        text=answer.text,
        refused=answer.refused,
        excerpts=[hit.chunk.id for hit in answer.hits],
        cited=list(answer.cited),
        invalid_citations=list(answer.invalid_citations),
        input_tokens=stats.usage.input_tokens if stats else None,
        output_tokens=stats.usage.output_tokens if stats else None,
        latency_ms=round(stats.latency_ms) if stats else None,
    )


# --------------------------------------------------------------- read / write ----


def save_run(folder: Path, config: RunConfig, answers: Iterable[RecordedAnswer]) -> int:
    """Write run.json and answers.jsonl. Returns how many answers were written."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run.json").write_text(
        json.dumps(asdict(config), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    count = 0
    with (folder / "answers.jsonl").open("w", encoding="utf-8") as out:
        for answer in answers:
            out.write(json.dumps(asdict(answer), ensure_ascii=False) + "\n")
            count += 1
    return count


def append_answer(folder: Path, answer: RecordedAnswer) -> None:
    """Add one answer to answers.jsonl: a long `generate` keeps what it already did."""
    with (folder / "answers.jsonl").open("a", encoding="utf-8") as out:
        out.write(json.dumps(asdict(answer), ensure_ascii=False) + "\n")


def save_config(folder: Path, config: RunConfig) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run.json").write_text(
        json.dumps(asdict(config), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def load_run(folder: Path) -> tuple[RunConfig, list[RecordedAnswer]]:
    if not (folder / "run.json").exists():
        raise FileNotFoundError(f"no run at {folder} (run.json is missing)")
    config = RunConfig(**json.loads((folder / "run.json").read_text(encoding="utf-8")))
    answers: list[RecordedAnswer] = []
    path = folder / "answers.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    for line in lines:
        if line.strip():
            answers.append(RecordedAnswer(**json.loads(line)))
    return config, answers


# ------------------------------------------------------------------ transcript ----

_HEADER = "=== "
_EXCERPT = re.compile(r"^\[(\d+)\] (.+)$")
_STATS = re.compile(r"^(\S+) · (\d+) in / (\d+) out tokens · ([\d.]+)s")
_LIST_ITEM = re.compile(r"^(\d+\.|[-*•]) ")


@dataclass(frozen=True, slots=True)
class TranscriptEntry:
    """One `vaglio ask --show-excerpts` output, as copied from the terminal."""

    question: str
    excerpt_labels: list[str]
    text: str
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: int | None = None


def _unwrap(lines: Sequence[str]) -> str:
    """Undo the terminal's line wrapping: join wrapped lines, keep paragraphs and list items."""
    paragraphs: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            paragraphs.append(" ".join(current))
            current.clear()

    for raw in lines:
        line = raw.strip()
        if not line:
            flush()
            continue
        if _LIST_ITEM.match(line) and current:
            paragraphs.append(" ".join(current))
            current.clear()
        current.append(line)
    flush()
    return "\n".join(paragraphs).strip()


def _entry(block: str) -> TranscriptEntry:
    lines = block.splitlines()
    question = lines[0].strip()
    labels: list[str] = []
    rest = lines[1:]
    while rest and (match := _EXCERPT.match(rest[0].strip())):
        if int(match.group(1)) != len(labels) + 1:
            raise ValueError(f"{question!r}: excerpts are not numbered 1, 2, 3...")
        labels.append(match.group(2).strip())
        rest = rest[1:]
    if not labels:
        raise ValueError(f"{question!r}: no excerpts ([1] Article ...) after the question")
    model: str | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    latency: int | None = None
    body: list[str] = []
    for line in rest:
        stripped = line.strip()
        stats = _STATS.match(stripped)
        if stats:
            model = stats.group(1)
            tokens_in, tokens_out = int(stats.group(2)), int(stats.group(3))
            latency = round(float(stats.group(4)) * 1000)
        elif not stripped.startswith("sources:"):
            body.append(line)
    text = _unwrap(body)
    if not text:
        raise ValueError(f"{question!r}: no answer text")
    return TranscriptEntry(question, labels, text, model, tokens_in, tokens_out, latency)


def parse_transcript(text: str) -> list[TranscriptEntry]:
    """Every '=== question' block in the text, in order."""
    blocks = [b for b in text.split("\n" + _HEADER) if b.strip()]
    if blocks and blocks[0].startswith(_HEADER):
        blocks[0] = blocks[0][len(_HEADER) :]
    elif blocks:
        blocks = blocks[1:]  # anything before the first header is not an answer
    return [_entry(block) for block in blocks]


# ---------------------------------------------------------------------- import ----


class TranscriptMismatchError(ValueError):
    """The transcript and today's retriever disagree: the import would attach wrong excerpts."""


def import_transcript(
    entries: Iterable[TranscriptEntry],
    questions: Sequence[Question],
    retriever: Retriever,
    *,
    k: int,
    lang: Lang,
) -> list[RecordedAnswer]:
    """Match each entry to its question and recover the excerpts' chunk ids.

    Raises when a question is unknown or answered twice, or when the retriever finds
    different excerpts than the transcript shows. Answers come back in question order.
    """
    by_text = {q.question.strip(): q for q in questions}
    recorded: dict[str, RecordedAnswer] = {}
    for entry in entries:
        question = by_text.get(entry.question.strip())
        if question is None:
            raise ValueError(f"not in the question set: {entry.question!r}")
        if question.id in recorded:
            raise ValueError(f"{question.id} is answered twice in the transcripts")
        hits = retriever.search(question.question, k)
        labels = [hit.chunk.label for hit in hits]
        if labels != entry.excerpt_labels:
            raise TranscriptMismatchError(
                f"{question.id}: the transcript shows {entry.excerpt_labels}, "
                f"the retriever finds {labels} ({retriever.name}, k={k})"
            )
        refused = entry.text == REFUSAL_TEXT[lang]
        cited, invalid = ([], []) if refused else parse_citations(entry.text, len(hits))
        recorded[question.id] = RecordedAnswer(
            question_id=question.id,
            text=entry.text,
            refused=refused,
            excerpts=[hit.chunk.id for hit in hits],
            cited=cited,
            invalid_citations=invalid,
            input_tokens=entry.input_tokens,
            output_tokens=entry.output_tokens,
            latency_ms=entry.latency_ms,
        )
    return [recorded[q.id] for q in questions if q.id in recorded]
