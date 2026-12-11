"""The report: Cohen's kappa, bad answers caught, false alarms, and the README table."""

from dataclasses import replace

import pytest

from vaglio.judges import Verdict
from vaglio.labels import Label
from vaglio.questions import Question, SourceRef
from vaglio.report import (
    JudgeReport,
    cohen_kappa,
    judge_report,
    relative_costs,
    to_markdown,
)
from vaglio.runs import RecordedAnswer

# ---------------------------------------------------------------------- kappa ----


def test_kappa_is_one_for_perfect_agreement() -> None:
    assert cohen_kappa(["yes", "no", "yes"], ["yes", "no", "yes"]) == 1.0


def test_kappa_worked_by_hand() -> None:
    # 10 items. Agree on 7 (p_o = 0.7).
    # rater A: 6 yes, 4 no; rater B: 5 yes, 5 no.
    # p_e = 0.6 * 0.5 + 0.4 * 0.5 = 0.5  ->  kappa = (0.7 - 0.5) / (1 - 0.5) = 0.4
    first = ["yes"] * 6 + ["no"] * 4
    second = ["yes"] * 4 + ["no"] * 2 + ["yes"] + ["no"] * 3

    assert cohen_kappa(first, second) == pytest.approx(0.4)


def test_a_judge_that_always_says_yes_scores_zero_kappa() -> None:
    # Agrees on 8 of 10 (80%), yet knows nothing: always "yes".
    human = ["yes"] * 8 + ["no"] * 2
    judge = ["yes"] * 10

    assert cohen_kappa(human, judge) == pytest.approx(0.0)


def test_kappa_below_zero_when_worse_than_chance() -> None:
    kappa = cohen_kappa(["yes", "no"], ["no", "yes"])

    assert kappa is not None
    assert kappa < 0


def test_kappa_is_undefined_without_items_or_variety() -> None:
    assert cohen_kappa([], []) is None
    assert cohen_kappa(["yes", "yes"], ["yes", "yes"]) is None
    with pytest.raises(ValueError, match="same items"):
        cohen_kappa(["yes"], [])


# --------------------------------------------------------------------- report ----


def _question(qid: str, split: str) -> Question:
    return Question(qid, "single", split, "Q?", "D?", "A.", "R.", (SourceRef(1),))  # type: ignore[arg-type]


QUESTIONS = {
    q.id: q for q in [_question(f"q0{n}", "dev" if n < 4 else "test") for n in range(1, 6)]
}
ANSWERS = [
    RecordedAnswer("q01", "good", False, ["c"]),
    RecordedAnswer("q02", "wrong", False, ["c"]),
    RecordedAnswer("q03", "invented", False, ["c"]),
    RecordedAnswer("q04", "Not in the documents.", True, ["c"]),
    RecordedAnswer("q05", "incomplete", False, ["c"]),
]
LABELS = {
    "q01": Label("q01", correct="yes", supported="yes"),
    "q02": Label("q02", correct="no", supported="no"),
    "q03": Label("q03", correct="partial", supported="no"),
    "q04": Label("q04", refusal_ok="no"),
    "q05": Label("q05", correct="partial", supported="yes"),
}


def _verdict(qid: str, **values: str) -> Verdict:
    return Verdict(qid, "naive", "fake", "v1", input_tokens=10, latency_ms=1000, **values)  # type: ignore[arg-type]


VERDICTS = {
    "q01": _verdict("q01", correct="partial", supported="yes"),  # false alarm
    "q02": _verdict("q02", correct="no", supported="no"),  # caught
    "q03": _verdict("q03", correct="yes", supported="yes"),  # missed
    "q04": _verdict("q04", refusal_ok="yes"),  # missed
    "q05": _verdict("q05", correct="yes", supported="yes"),  # neither good nor bad
}


def test_report_counts_bad_answers_caught_and_false_alarms() -> None:
    report = judge_report(ANSWERS, LABELS, VERDICTS, QUESTIONS)

    assert (report.bad_caught, report.bad_total) == (1, 3)
    assert (report.false_alarms, report.good_total) == (1, 1)
    assert (report.correct.matched, report.correct.total) == (1, 4)
    assert (report.supported.matched, report.supported.total) == (3, 4)
    assert (report.refusal_ok.matched, report.refusal_ok.total) == (0, 1)
    assert report.input_tokens == 50
    assert report.latency_ms == 5000


def test_report_keeps_to_the_split() -> None:
    report = judge_report(ANSWERS, LABELS, VERDICTS, QUESTIONS, "test")

    assert report.split == "test"
    assert (report.bad_caught, report.bad_total) == (0, 1)
    assert report.correct.total == 1


def test_report_counts_missing_verdicts_without_guessing() -> None:
    verdicts = {**VERDICTS, "q02": Verdict("q02", "naive", "fake", "v1", error="no JSON object")}

    report = judge_report(ANSWERS, LABELS, verdicts, QUESTIONS)

    assert report.no_verdict == 1
    assert report.bad_total == 2


def test_report_lists_disagreements() -> None:
    report = judge_report(ANSWERS, LABELS, VERDICTS, QUESTIONS, "dev")

    assert [(d.question_id, d.field, d.human, d.judge) for d in report.disagreements] == [
        ("q01", "correct", "yes", "partial"),
        ("q03", "correct", "partial", "yes"),
        ("q03", "supported", "no", "yes"),
    ]


def test_costs_are_shown_relative_to_the_most_expensive_judge() -> None:
    def priced(model: str, cost: float) -> dict[str, Verdict]:
        return {q: replace(v, model=model, cost_usd=cost) for q, v in VERDICTS.items()}

    local = judge_report(ANSWERS, LABELS, VERDICTS, QUESTIONS)
    small = judge_report(ANSWERS, LABELS, priced("small", 0.01), QUESTIONS)
    large = judge_report(ANSWERS, LABELS, priced("large", 0.04), QUESTIONS)

    costs = relative_costs([local, small, large])

    assert costs == {local.name: "unknown", small.name: "-75%", large.name: "most expensive"}


def test_markdown_table_has_one_row_per_judge() -> None:
    report = judge_report(ANSWERS, LABELS, VERDICTS, QUESTIONS)

    table = to_markdown([report]).splitlines()

    assert table[0].startswith("| Judge | Bad answers caught")
    assert table[2].startswith("| **★ naive-v1 · fake** | 1/3 (33%) | 1/1 (100%)")
    assert table[-1].startswith("Best judge (top results at the lowest cost): naive-v1 · fake")


def test_costs_are_computed_from_tokens_when_the_verdict_has_none() -> None:
    from vaglio.llm.pricing import Price, PriceTable
    from vaglio.report import verdict_cost

    prices = PriceTable({"anthropic/small": Price(1.0, 5.0)})
    priced = Verdict("q01", "naive", "anthropic:small", "v1", input_tokens=1000, output_tokens=200)
    unpriced = replace(priced, model="anthropic:unknown")
    saved = replace(priced, cost_usd=0.5)

    assert verdict_cost(priced, prices) == 0.002  # 1000 * 1 + 200 * 5, per million tokens
    assert verdict_cost(unpriced, prices) is None
    assert verdict_cost(saved, prices) == 0.5
    assert verdict_cost(priced, None) is None
    assert verdict_cost(replace(priced, model="ollama:m"), prices) == 0.0


def _priced(model: str, cost: float, verdicts: dict[str, Verdict] = VERDICTS) -> JudgeReport:
    priced = {
        q: replace(v, model=model, cost_usd=cost / len(verdicts)) for q, v in verdicts.items()
    }
    return judge_report(ANSWERS, LABELS, priced, QUESTIONS)


def test_judges_are_ordered_by_model_size_then_prompt() -> None:
    from vaglio.report import judge_sort_key

    reports = [
        replace(_priced("anthropic:claude-opus-5-5", 1.0), judge="naive"),
        replace(
            _priced("anthropic:claude-haiku-5-5", 0.1), judge="calibrated", prompt_version="v2"
        ),
        replace(_priced("anthropic:claude-haiku-5-5", 0.1), judge="naive"),
        replace(_priced("ollama:gemma3:12b", 0.0), judge="naive"),
    ]

    ordered = [(r.model, r.judge) for r in sorted(reports, key=judge_sort_key)]

    assert ordered == [
        ("ollama:gemma3:12b", "naive"),
        ("anthropic:claude-haiku-5-5", "naive"),
        ("anthropic:claude-haiku-5-5", "calibrated"),
        ("anthropic:claude-opus-5-5", "naive"),
    ]


def test_best_judge_prefers_the_cheapest_among_equals() -> None:
    from vaglio.report import best_judge, best_summary

    small = _priced("anthropic:small", 0.03)
    large = _priced("anthropic:large", 1.0)

    assert best_judge([large, small]) is small
    summary = best_summary([large, small])
    assert summary is not None
    assert summary.startswith(
        "Best judge (top results at the lowest cost): naive-v1 · anthropic:small"
    )
    assert "97% cheaper than the most expensive judge" in summary
    assert "same false alarms as naive-v1 · anthropic:large and costs 97% less" in summary


def test_best_summary_reports_differences_when_results_differ() -> None:
    from vaglio.report import best_summary

    stronger = {**VERDICTS, "q03": replace(VERDICTS["q03"], supported="no")}  # catches one more
    small = _priced("anthropic:small", 0.03)
    large = _priced("anthropic:large", 1.0, stronger)

    summary = best_summary([small, large])

    assert summary is not None
    assert summary.startswith(
        "Best judge (top results at the lowest cost): naive-v1 · anthropic:large"
    )
    assert "the most expensive judge" in summary
    assert "costs" not in summary.split("judge,")[-1]  # nobody else matches its results
