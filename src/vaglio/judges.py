"""Judges: something that labels an answer the way a person would, so it can be measured.

    Judge.judge(item) -> Verdict      same fields as a human Label, plus a rationale

Every judge sits behind the `Judge` interface and is chosen by name, like retrievers and
providers. `LLMJudge` is one model plus one prompt file:

    prompts/judge-<name>-<version>.md   written by a person: what to check and how
    OUTPUT_FORMAT                       added by the code: the JSON the parser expects

The prompt may use these placeholders: {question}, {excerpts} and {answer}, and {expected}
(the reference answer written by a person). A judge whose prompt has no {expected} judges like
a reviewer in production would, without a reference. No judge ever sees the human label.

Verdicts are frozen next to the answers they judge, like human labels:

    runs/<run>/judgments-<judge>-<version>-<model>.jsonl
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Protocol, cast, get_args

from vaglio.answer import format_excerpts, load_prompt
from vaglio.corpus import Chunk
from vaglio.labels import Correct, Field, YesNo, fields_for
from vaglio.llm import Generator, LLMError, Message
from vaglio.retrieval import Hit
from vaglio.runs import RecordedAnswer

PLACEHOLDER_TODO = "TODO (owner)"
_ALLOWED: dict[Field, tuple[str, ...]] = {
    "correct": get_args(Correct),
    "supported": get_args(YesNo),
    "refusal_ok": get_args(YesNo),
}
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_COMMENT = re.compile(r"<!--.*?-->\s*", re.DOTALL)

OUTPUT_FORMAT: dict[bool, str] = {
    False: """
Reply with one JSON object and nothing else:
{"correct": "yes" | "partial" | "no", "supported": "yes" | "no", "rationale": "<one sentence>"}
""",
    True: """
The model refused to answer. Reply with one JSON object and nothing else:
{"refusal_ok": "yes" | "no", "rationale": "<one sentence>"}
""",
}


@dataclass(frozen=True, slots=True)
class JudgeItem:
    """What a judge sees: the question, the excerpts the model saw, and its answer."""

    question_id: str
    question: str
    excerpts: list[Chunk]
    answer: RecordedAnswer
    expected: str = ""  # the reference answer; used only by prompts with {expected}


@dataclass(frozen=True, slots=True)
class Verdict:
    question_id: str
    judge: str
    model: str
    prompt_version: str
    correct: Correct | None = None
    supported: YesNo | None = None
    refusal_ok: YesNo | None = None
    rationale: str = ""
    error: str | None = None  # the output could not be read: counted, never guessed
    raw: str = ""  # what the model wrote, for debugging and for the report
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: int | None = None
    cost_usd: float | None = None


class Judge(Protocol):
    @property
    def name(self) -> str: ...

    def judge(self, item: JudgeItem) -> Verdict: ...


# --------------------------------------------------------------------- parsing ----


def parse_verdict(text: str, fields: Iterable[Field]) -> tuple[dict[str, str], str | None]:
    """The labels and rationale in a model's reply, or an error saying what was wrong.

    Tolerates what local models often add: <think> blocks, ```json fences, text around
    the object, upper case values. Never guesses a missing or invalid value.
    """
    cleaned = _THINK.sub("", text)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end < start:
        return {}, "no JSON object in the reply"
    try:
        raw: object = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as error:
        return {}, f"invalid JSON ({error.msg})"
    if not isinstance(raw, dict):
        return {}, "the JSON is not an object"
    data = cast(dict[str, object], raw)
    values: dict[str, str] = {}
    for name in fields:
        value = str(data.get(name, "")).strip().lower()
        if value not in _ALLOWED[name]:
            return {}, f"{name} is {data.get(name)!r}, expected one of {_ALLOWED[name]}"
        values[name] = value
    values["rationale"] = str(data.get("rationale", "")).strip()
    return values, None


# ------------------------------------------------------------------- LLM judge ----


class LLMJudge:
    """A judge made of one model and one prompt file."""

    def __init__(
        self,
        name: str,
        generator: Generator,
        template: str,
        *,
        prompt_version: str = "v1",
        max_tokens: int = 1500,
    ) -> None:
        if PLACEHOLDER_TODO in template:
            raise ValueError(f"the prompt of judge '{name}' still has {PLACEHOLDER_TODO} in it")
        self.name = name
        self._generator = generator
        self._template = _COMMENT.sub("", template)  # notes for people, not for the model
        self.uses_reference = "{expected}" in self._template
        self._prompt_version = prompt_version
        self._max_tokens = max_tokens

    @classmethod
    def from_prompt_file(
        cls,
        name: str,
        generator: Generator,
        version: str = "v1",
        folder: Path | None = None,
        *,
        max_tokens: int = 1500,
    ) -> LLMJudge:
        template = load_prompt(version, folder, kind=f"judge-{name}")
        return cls(name, generator, template, prompt_version=version, max_tokens=max_tokens)

    @property
    def model(self) -> str:
        return f"{self._generator.provider}:{self._generator.model}"

    def build_prompt(self, item: JudgeItem) -> str:
        hits = [Hit(chunk, 0.0, n) for n, chunk in enumerate(item.excerpts, start=1)]
        body = (
            self._template.replace("{question}", item.question)
            .replace("{excerpts}", format_excerpts(hits))
            .replace("{answer}", item.answer.text)
            .replace("{expected}", item.expected)
        )
        return body.rstrip() + "\n" + OUTPUT_FORMAT[item.answer.refused]

    def judge(self, item: JudgeItem) -> Verdict:
        base = Verdict(item.question_id, self.name, self.model, self._prompt_version)
        try:
            generation = self._generator.generate(
                [Message("user", self.build_prompt(item))], max_tokens=self._max_tokens
            )
        except LLMError as error:
            return replace(base, error=f"model call failed: {error}")
        values, error = parse_verdict(generation.text, fields_for(item.answer))
        usage = generation.stats.usage
        if error and (usage.output_tokens or 0) >= self._max_tokens:
            # Models that think before answering can spend the whole budget on thinking.
            error = f"reply cut off at {self._max_tokens} tokens: raise --max-tokens ({error})"
        return replace(
            base,
            correct=cast(Correct | None, values.get("correct")),
            supported=cast(YesNo | None, values.get("supported")),
            refusal_ok=cast(YesNo | None, values.get("refusal_ok")),
            rationale=values.get("rationale", ""),
            error=error,
            raw=generation.text,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            latency_ms=round(generation.stats.latency_ms),
            cost_usd=generation.stats.cost_usd,
        )


# ---------------------------------------------------------------- on disk ----


def judgments_path(run_folder: Path, judge: str, version: str, model: str) -> Path:
    """runs/<run>/judgments-naive-v1-ollama-gemma3-12b.jsonl"""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", model)
    return run_folder / f"judgments-{judge}-{version}-{slug}.jsonl"


def find_judgments(run_folder: Path) -> list[Path]:
    """Every verdict file of a run, in a stable order."""
    return sorted(run_folder.glob("judgments-*.jsonl"))


def load_verdicts(path: Path) -> dict[str, Verdict]:
    if not path.exists():
        return {}
    verdicts: dict[str, Verdict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            verdict = Verdict(**json.loads(line))
            verdicts[verdict.question_id] = verdict
    return verdicts


def save_verdicts(path: Path, verdicts: Mapping[str, Verdict]) -> None:
    """Rewrite the file sorted by question id (same rules as human labels)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(asdict(verdicts[q]), ensure_ascii=False) for q in sorted(verdicts)]
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(path)
