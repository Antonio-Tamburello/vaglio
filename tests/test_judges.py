"""Judges: the prompt they see, how their replies are read, and verdicts on disk."""

from collections.abc import Sequence
from pathlib import Path

import pytest

from vaglio.corpus import Chunk
from vaglio.judges import (
    JudgeItem,
    LLMJudge,
    Verdict,
    judgments_path,
    load_verdicts,
    parse_verdict,
    save_verdicts,
)
from vaglio.llm import CallStats, Generation, LLMError, Message, Usage
from vaglio.runs import RecordedAnswer

TEMPLATE = """<!-- a note for people -->
Judge this answer.
Question: {question}
Excerpts:
{excerpts}
Answer: {answer}
"""


class ScriptedGenerator:
    """Replies with the next scripted text and remembers the prompts it was sent."""

    provider = "scripted"
    model = "judge"

    def __init__(self, *replies: str) -> None:
        self._replies = list(replies)
        self.prompts: list[str] = []

    def generate(
        self, messages: Sequence[Message], *, max_tokens: int = 1024, temperature: float = 0.0
    ) -> Generation:
        self.prompts.append(messages[-1].content)
        reply = self._replies.pop(0)
        if reply == "RAISE":
            raise LLMError("connection refused")
        stats = CallStats("scripted", "judge", Usage(100, 20), 1234.4, 0.0)
        return Generation(reply, stats)


@pytest.fixture
def item(mini_chunks: list[Chunk]) -> JudgeItem:
    by_id = {c.id: c for c in mini_chunks}
    answer = RecordedAnswer("q01", "Yes, during a storm [1].", False, ["en:art1:1"], cited=[1])
    return JudgeItem("q01", "May the keeper refuse visitors?", [by_id["en:art1:1"]], answer)


# --------------------------------------------------------------------- parsing ----


def test_parse_verdict_reads_a_plain_object() -> None:
    values, error = parse_verdict(
        '{"correct": "partial", "supported": "yes", "rationale": "misses one case"}',
        ["correct", "supported"],
    )

    assert error is None
    assert values == {"correct": "partial", "supported": "yes", "rationale": "misses one case"}


def test_parse_verdict_tolerates_think_blocks_fences_and_case() -> None:
    reply = (
        '<think>{"correct": "no"} maybe</think>\nHere it is:\n```json\n'
        '{"refusal_ok": "YES", "rationale": "not in the GDPR"}\n```'
    )

    values, error = parse_verdict(reply, ["refusal_ok"])

    assert error is None
    assert values["refusal_ok"] == "yes"


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        ("I think it is correct.", "no JSON object"),
        ('{"correct": "yes", "supported": }', "invalid JSON"),
        ('{"correct": "mostly", "supported": "yes"}', "correct is 'mostly'"),
        ('{"correct": "yes"}', "supported is None"),
    ],
)
def test_parse_verdict_never_guesses(reply: str, message: str) -> None:
    values, error = parse_verdict(reply, ["correct", "supported"])

    assert values == {}
    assert error is not None
    assert message in error


# ------------------------------------------------------------------- LLM judge ----


def test_the_prompt_has_question_excerpts_answer_and_format(item: JudgeItem) -> None:
    judge = LLMJudge("naive", ScriptedGenerator(), TEMPLATE)

    prompt = judge.build_prompt(item)

    assert "a note for people" not in prompt
    assert "Question: May the keeper refuse visitors?" in prompt
    assert "[1] Article 1(2)" in prompt
    assert "Answer: Yes, during a storm [1]." in prompt
    assert '"supported": "yes" | "no"' in prompt
    assert "refusal_ok" not in prompt


def test_a_refusal_is_asked_only_refusal_ok(item: JudgeItem) -> None:
    refusal = RecordedAnswer("q02", "The documents do not contain it.", True, ["en:art1:1"])
    judge = LLMJudge("naive", ScriptedGenerator(), TEMPLATE)

    prompt = judge.build_prompt(JudgeItem("q02", "Fines?", item.excerpts, refusal))

    assert '"refusal_ok": "yes" | "no"' in prompt
    assert '"correct"' not in prompt


def test_judge_returns_a_verdict_with_its_cost(item: JudgeItem) -> None:
    reply = '{"correct": "yes", "supported": "yes", "rationale": "matches [1]"}'
    judge = LLMJudge("naive", ScriptedGenerator(reply), TEMPLATE)

    verdict = judge.judge(item)

    assert verdict == Verdict(
        question_id="q01",
        judge="naive",
        model="scripted:judge",
        prompt_version="v1",
        correct="yes",
        supported="yes",
        rationale="matches [1]",
        raw=reply,
        input_tokens=100,
        output_tokens=20,
        latency_ms=1234,
        cost_usd=0.0,
    )


def test_an_unreadable_reply_becomes_an_error_not_a_label(item: JudgeItem) -> None:
    judge = LLMJudge("naive", ScriptedGenerator("Looks fine to me."), TEMPLATE)

    verdict = judge.judge(item)

    assert verdict.correct is None
    assert verdict.error == "no JSON object in the reply"
    assert verdict.raw == "Looks fine to me."


def test_a_reply_cut_at_the_token_budget_says_so(item: JudgeItem) -> None:
    judge = LLMJudge("naive", ScriptedGenerator('{"correct": "no", "rat'), TEMPLATE, max_tokens=20)

    verdict = judge.judge(item)  # the scripted reply reports 20 output tokens

    assert verdict.error is not None
    assert verdict.error.startswith("reply cut off at 20 tokens: raise --max-tokens")


def test_a_failed_call_becomes_an_error(item: JudgeItem) -> None:
    verdict = LLMJudge("naive", ScriptedGenerator("RAISE"), TEMPLATE).judge(item)

    assert verdict.error is not None
    assert "connection refused" in verdict.error


def test_a_prompt_still_to_write_is_refused() -> None:
    with pytest.raises(ValueError, match=r"still has TODO \(owner\)"):
        LLMJudge("naive", ScriptedGenerator(), "TODO (owner): write me {answer}")


def test_expected_is_filled_only_where_the_prompt_asks_for_it(item: JudgeItem) -> None:
    with_reference = LLMJudge("cal", ScriptedGenerator(), "Reference: {expected}\n{answer}")
    without = LLMJudge("naive", ScriptedGenerator(), TEMPLATE)
    item = JudgeItem(item.question_id, item.question, item.excerpts, item.answer, "Yes.")

    assert with_reference.uses_reference
    assert with_reference.build_prompt(item).startswith("Reference: Yes.")
    assert not without.uses_reference


def test_from_prompt_file_reads_judge_name_version(tmp_path: Path, item: JudgeItem) -> None:
    (tmp_path / "judge-strict-v2.md").write_text("Strict. {answer}", encoding="utf-8")

    judge = LLMJudge.from_prompt_file("strict", ScriptedGenerator(), "v2", folder=tmp_path)

    assert judge.build_prompt(item).startswith("Strict. Yes, during a storm [1].")


# ---------------------------------------------------------------- on disk ----


def test_judgments_path_turns_the_model_into_a_file_name() -> None:
    path = judgments_path(Path("runs/base"), "naive", "v1", "ollama:gemma3:12b")

    assert path == Path("runs/base/judgments-naive-v1-ollama-gemma3-12b.jsonl")


def test_verdicts_round_trip() -> None:
    path = Path("runs/base/judgments.jsonl")
    verdicts = {
        "q02": Verdict("q02", "naive", "m", "v1", refusal_ok="no"),
        "q01": Verdict("q01", "naive", "m", "v1", error="no JSON object in the reply"),
    }

    save_verdicts(path, verdicts)

    assert load_verdicts(path) == verdicts
    assert load_verdicts(Path("missing.jsonl")) == {}
