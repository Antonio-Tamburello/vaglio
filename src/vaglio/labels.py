"""Human labels: a person's verdict on each frozen answer. The reference judges are scored against.

Stored next to the answers they judge, one JSON object per line:

    runs/<run>/labels-human.jsonl
    {"question_id": "q21", "correct": "partial", "supported": "yes", "refusal_ok": null, "note": ""}

What a label holds depends on the answer:

- the model **answered**: `correct` (yes / partial / no) and `supported` (yes / no: every claim
  comes from the excerpts it was given). `refusal_ok` stays null.
- the model **refused**: `refusal_ok` (yes / no: was saying "not in the documents" right?).
  `correct` and `supported` stay null.

The criteria behind each value are in LABELING.md.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal, cast, get_args

from vaglio.runs import RecordedAnswer

Correct = Literal["yes", "partial", "no"]
YesNo = Literal["yes", "no"]
Field = Literal["correct", "supported", "refusal_ok"]

HUMAN_LABELS = "labels-human.jsonl"
# The same labels after reviewing the judges' disagreements against LABELING.md. The original
# file is never changed, so a judge can be measured against both.
REVIEWED_LABELS = "labels-human-reviewed.jsonl"


@dataclass(frozen=True, slots=True)
class Label:
    question_id: str
    correct: Correct | None = None
    supported: YesNo | None = None
    refusal_ok: YesNo | None = None
    note: str = ""

    def with_value(self, field: Field, value: str) -> Label:
        """A copy with one field set, after checking the value is allowed for that field."""
        allowed = get_args(Correct) if field == "correct" else get_args(YesNo)
        if value not in allowed:
            raise ValueError(f"{field} must be one of {', '.join(allowed)}, not {value!r}")
        return replace(self, **{field: value})


def fields_for(answer: RecordedAnswer) -> tuple[Field, ...]:
    """Which labels this answer needs: a refusal is judged on one axis, an answer on two."""
    return ("refusal_ok",) if answer.refused else ("correct", "supported")


def missing(label: Label | None, answer: RecordedAnswer) -> list[Field]:
    """The fields this answer still needs. All of them when there is no label yet."""
    if label is None:
        return list(fields_for(answer))
    return [f for f in fields_for(answer) if getattr(label, f) is None]


def check(label: Label, answer: RecordedAnswer) -> None:
    """Reject a label that fills a field this kind of answer does not have."""
    extra = [
        f
        for f in ("correct", "supported", "refusal_ok")
        if f not in fields_for(answer) and getattr(label, f) is not None
    ]
    if extra:
        kind = "a refusal" if answer.refused else "an answer"
        raise ValueError(f"{label.question_id}: {', '.join(extra)} does not apply to {kind}")


# --------------------------------------------------------------- read / write ----


def load_labels(path: Path) -> dict[str, Label]:
    """Labels by question id. A missing file means nothing is labelled yet."""
    if not path.exists():
        return {}
    labels: dict[str, Label] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        raw = cast(dict[str, object], json.loads(line))
        try:
            label = Label(question_id=str(raw["question_id"]), note=str(raw.get("note") or ""))
            for field in ("correct", "supported", "refusal_ok"):
                value = raw.get(field)
                if value is not None:
                    label = label.with_value(field, str(value))
        except (KeyError, ValueError) as error:
            raise ValueError(f"{path}:{number}: {error}") from error
        if label.question_id in labels:
            raise ValueError(f"{path}:{number}: duplicate {label.question_id}")
        labels[label.question_id] = label
    return labels


def save_labels(path: Path, labels: Mapping[str, Label]) -> None:
    """Rewrite the whole file, sorted by question id, so diffs stay small and readable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(asdict(labels[qid]), ensure_ascii=False) for qid in sorted(labels)]
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(path)  # never leave a half-written file behind


def progress(labels: Mapping[str, Label], answers: Iterable[RecordedAnswer]) -> tuple[int, int]:
    """(complete, total): how many answers have every label they need."""
    items = list(answers)
    done = sum(1 for a in items if not missing(labels.get(a.question_id), a))
    return done, len(items)
