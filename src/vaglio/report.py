"""How far each judge agrees with the person: the measurement Vaglio exists for.

For every judge of a run, against `labels-human.jsonl`, split by dev / test:

- **agreement** on each label: how often the judge gives the same value as the person;
- **Cohen's kappa** on the same labels: agreement corrected for chance. A judge that says "yes"
  to everything agrees often when most answers are good, and still scores a kappa near 0;
- **bad answers caught**: of the answers the person marked bad (any label "no"), how many the
  judge did not approve. The number that matters in production: a judge that approves a bad
  answer hides it;
- **false alarms**: good answers (everything "yes") that the judge did not approve;
- tokens, latency and cost of the judge.

A judge *approves* an answer when it gives correct=yes and supported=yes, and a refusal when it
gives refusal_ok=yes. Answers without a readable verdict are counted, never guessed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from vaglio.judges import Verdict
from vaglio.labels import Field, Label, fields_for
from vaglio.llm.pricing import FREE_PROVIDERS, PriceTable, estimate_cost
from vaglio.llm.types import Usage
from vaglio.questions import Question, Split
from vaglio.runs import RecordedAnswer


def cohen_kappa(first: Sequence[str], second: Sequence[str]) -> float | None:
    """Agreement between two raters beyond what chance alone would give.

        kappa = (p_o - p_e) / (1 - p_e)

    p_o: share of items where they agree. p_e: share expected by chance, from how often each
    rater uses each value. 1 = perfect, 0 = no better than chance, < 0 = worse than chance.
    None when it is undefined: no items, or both raters always give the same single value.
    """
    if len(first) != len(second):
        raise ValueError("both raters must label the same items")
    n = len(first)
    if n == 0:
        return None
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / n
    values = set(first) | set(second)
    expected = sum((first.count(v) / n) * (second.count(v) / n) for v in values)
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


@dataclass(frozen=True, slots=True)
class Agreement:
    matched: int
    total: int
    kappa: float | None

    @property
    def rate(self) -> float | None:
        return self.matched / self.total if self.total else None


@dataclass(frozen=True, slots=True)
class Disagreement:
    question_id: str
    field: Field
    human: str
    judge: str


@dataclass(frozen=True, slots=True)
class JudgeReport:
    judge: str
    prompt_version: str
    model: str
    split: str
    correct: Agreement
    supported: Agreement
    refusal_ok: Agreement
    bad_total: int
    bad_caught: int
    good_total: int
    false_alarms: int
    no_verdict: int
    input_tokens: int
    output_tokens: int
    latency_ms: int
    cost_usd: float | None
    disagreements: list[Disagreement] = field(default_factory=list[Disagreement])

    @property
    def name(self) -> str:
        return f"{self.judge}-{self.prompt_version} · {self.model}"


def is_bad(label: Label) -> bool:
    """The person found a problem: any of its labels is "no"."""
    return "no" in (label.correct, label.supported, label.refusal_ok)


def is_good(label: Label, answer: RecordedAnswer) -> bool:
    """The person found nothing to fix: every label it needs is "yes"."""
    return all(getattr(label, f) == "yes" for f in fields_for(answer))


def approves(verdict: Verdict, answer: RecordedAnswer) -> bool:
    return all(getattr(verdict, f) == "yes" for f in fields_for(answer))


def verdict_cost(verdict: Verdict, prices: PriceTable | None) -> float | None:
    """The cost saved with the verdict, or one computed now from its tokens and your prices.

    Verdicts keep their tokens, so a judge run before a prices file existed can still be
    priced later. Unknown stays unknown: never a guessed zero.
    """
    if verdict.cost_usd is not None or prices is None:
        return verdict.cost_usd
    provider, _, model = verdict.model.partition(":")
    usage = Usage(verdict.input_tokens, verdict.output_tokens)
    return estimate_cost(usage, prices.price_for(provider, model))


def _agreement(pairs: list[tuple[str, str]]) -> Agreement:
    humans = [h for h, _ in pairs]
    judges = [j for _, j in pairs]
    matched = sum(h == j for h, j in pairs)
    return Agreement(matched, len(pairs), cohen_kappa(humans, judges))


def judge_report(
    answers: Sequence[RecordedAnswer],
    labels: Mapping[str, Label],
    verdicts: Mapping[str, Verdict],
    questions: Mapping[str, Question],
    split: Split | None = None,
    prices: PriceTable | None = None,
) -> JudgeReport:
    """Compare one judge with the person on the answers of one split (None: all of them)."""
    pairs: dict[Field, list[tuple[str, str]]] = {"correct": [], "supported": [], "refusal_ok": []}
    disagreements: list[Disagreement] = []
    bad_total = bad_caught = good_total = false_alarms = no_verdict = 0
    tokens_in = tokens_out = latency = 0
    cost: float | None = 0.0
    sample = next(iter(verdicts.values()))
    for answer in answers:
        qid = answer.question_id
        if split is not None and questions[qid].split != split:
            continue
        label = labels.get(qid)
        verdict = verdicts.get(qid)
        if label is None:
            continue
        if verdict is None or verdict.error:
            no_verdict += 1
            continue
        tokens_in += verdict.input_tokens or 0
        tokens_out += verdict.output_tokens or 0
        latency += verdict.latency_ms or 0
        call_cost = verdict_cost(verdict, prices)
        cost = None if cost is None or call_cost is None else cost + call_cost
        for name in fields_for(answer):
            human, judged = getattr(label, name), getattr(verdict, name)
            if human is None or judged is None:
                continue
            pairs[name].append((human, judged))
            if human != judged:
                disagreements.append(Disagreement(qid, name, human, judged))
        if is_bad(label):
            bad_total += 1
            bad_caught += not approves(verdict, answer)
        elif is_good(label, answer):
            good_total += 1
            false_alarms += not approves(verdict, answer)
    return JudgeReport(
        judge=sample.judge,
        prompt_version=sample.prompt_version,
        model=sample.model,
        split=split or "all",
        correct=_agreement(pairs["correct"]),
        supported=_agreement(pairs["supported"]),
        refusal_ok=_agreement(pairs["refusal_ok"]),
        bad_total=bad_total,
        bad_caught=bad_caught,
        good_total=good_total,
        false_alarms=false_alarms,
        no_verdict=no_verdict,
        input_tokens=tokens_in,
        output_tokens=tokens_out,
        latency_ms=latency,
        cost_usd=cost,
        disagreements=disagreements,
    )


# ------------------------------------------------------------------ formatting ----


def fmt_agreement(agreement: Agreement) -> str:
    """'14/32 (44%) κ 0.05'"""
    if not agreement.total:
        return "-"
    rate = f"{agreement.matched}/{agreement.total} ({agreement.rate:.0%})"
    kappa = "κ n/a" if agreement.kappa is None else f"κ {agreement.kappa:.2f}"
    return f"{rate} {kappa}"


def fmt_ratio(part: int, whole: int) -> str:
    return f"{part}/{whole} ({part / whole:.0%})" if whole else "-"


COST_HEADER = "Cost vs most expensive"
_FAMILY_ORDER = ("qwen", "gemma", "llama", "mistral", "haiku", "sonnet", "opus", "fable")
_JUDGE_ORDER = {"naive": 0, "calibrated": 1}


def judge_sort_key(report: JudgeReport) -> tuple[int, int, str, int, str]:
    """By model (local first, then hosted from smallest to largest), then by prompt version."""
    provider, _, model = report.model.partition(":")
    local = 0 if provider in FREE_PROVIDERS else 1
    family = next((i for i, name in enumerate(_FAMILY_ORDER) if name in model), len(_FAMILY_ORDER))
    return (local, family, model, _JUDGE_ORDER.get(report.judge, 9), report.prompt_version)


def relative_costs(reports: Sequence[JudgeReport]) -> dict[str, str]:
    """How much less each judge costs than the most expensive one: "-97%".

    Public files show no prices, only these relative savings.
    """
    known = [r.cost_usd for r in reports if r.cost_usd]
    top = max(known) if known else None
    shown: dict[str, str] = {}
    for r in reports:
        if r.cost_usd is None:
            shown[r.name] = "unknown"
        elif r.cost_usd == 0 or top is None:
            shown[r.name] = "free (local)"
        elif r.cost_usd == top:
            shown[r.name] = "most expensive"
        else:
            shown[r.name] = f"-{1 - r.cost_usd / top:.0%}"
    return shown


def _results(report: JudgeReport) -> tuple[float, int]:
    """What a judge is for: catch bad answers (share caught), without false alarms."""
    rate = report.bad_caught / report.bad_total if report.bad_total else 0.0
    return (rate, -report.false_alarms)


def _kappa_value(report: JudgeReport) -> float:
    return round(report.correct.kappa, 2) if report.correct.kappa is not None else -1.0


def _cost(report: JudgeReport) -> float:
    return float("inf") if report.cost_usd is None else report.cost_usd


def best_judge(reports: Sequence[JudgeReport]) -> JudgeReport | None:
    """The best value: the top results (bad answers caught, then false alarms) at the lowest cost.

    Among the judges with the top results, the cheapest model wins; among that model's
    prompts, the one with the highest kappa on correct. A free local judge with the top
    results would win; a judge with unknown cost comes last.
    """
    if not reports:
        return None
    top = max(_results(r) for r in reports)
    tied = [r for r in reports if _results(r) == top]
    cheapest_model = min(tied, key=_cost).model
    return max((r for r in tied if r.model == cheapest_model), key=_kappa_value)


def best_summary(reports: Sequence[JudgeReport]) -> str | None:
    """The best-value judge, and what it saves against the most expensive judge as good as it."""
    best = best_judge(reports)
    if best is None:
        return None
    known = [r.cost_usd for r in reports if r.cost_usd]
    top = max(known) if known else None
    results = (
        f"{best.bad_caught}/{best.bad_total} bad answers caught, "
        f"{best.false_alarms}/{best.good_total} false alarms, {_cost_text(best, top)}, "
        f"κ on correct {_kappa_text(best)}"
    )
    text = f"Best judge (top results at the lowest cost): {best.name} ({results})."
    equals = [r for r in reports if _results(r) == _results(best) and r.cost_usd is not None]
    priciest = max(equals, key=_cost, default=None)
    if priciest is None or priciest.model == best.model or not priciest.cost_usd:
        return text
    saving = 1 - (best.cost_usd or 0.0) / priciest.cost_usd
    return (
        f"{text} It catches the same bad answers with the same false alarms as "
        f"{priciest.name} and costs {saving:.0%} less (κ on correct {_kappa_text(priciest)})."
    )


def _cost_text(report: JudgeReport, top: float | None) -> str:
    """'97% cheaper than the most expensive judge', 'free (local)', 'the most expensive judge'."""
    if report.cost_usd is None or top is None:
        return "cost unknown"
    if report.cost_usd == 0:
        return "free (local)"
    if report.cost_usd == top:
        return "the most expensive judge"
    return f"{1 - report.cost_usd / top:.0%} cheaper than the most expensive judge"


def _kappa_text(report: JudgeReport) -> str:
    kappa = report.correct.kappa
    return "n/a" if kappa is None else f"{kappa:.2f}"


def to_markdown(reports: Sequence[JudgeReport]) -> str:
    """A table for the README: same numbers as the terminal, relative costs only."""
    costs = relative_costs(reports)
    best = best_judge(reports)
    lines = [
        "| Judge | Bad answers caught | False alarms | correct | supported | refusal_ok "
        f"| Time | {COST_HEADER} |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in reports:
        name = f"**★ {r.name}**" if r is best else r.name
        lines.append(
            f"| {name} | {fmt_ratio(r.bad_caught, r.bad_total)} "
            f"| {fmt_ratio(r.false_alarms, r.good_total)} | {fmt_agreement(r.correct)} "
            f"| {fmt_agreement(r.supported)} | {fmt_agreement(r.refusal_ok)} "
            f"| {r.latency_ms / 1000:.0f}s | {costs[r.name]} |"
        )
    summary = best_summary(reports)
    if summary:
        lines += ["", summary]
    return "\n".join(lines)
