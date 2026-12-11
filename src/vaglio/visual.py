"""The visual report: one HTML page, one SVG chart and one JSON file, from a run's results.

    reports/index.html    the full report, self-contained (no scripts, works offline)
    reports/judges.svg    the chart for the README (GitHub shows SVG images, not HTML)
    reports/results.json  the same numbers, for a website to render in its own style

Written by hand with no dependencies: inline CSS and SVG, light and dark themes. Costs are
shown only relative to the most expensive judge, never as prices.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from html import escape
from pathlib import Path

from vaglio.corpus import Chunk
from vaglio.judges import Verdict
from vaglio.labels import Label, fields_for
from vaglio.questions import Question
from vaglio.report import (
    COST_HEADER,
    JudgeReport,
    approves,
    best_judge,
    best_summary,
    is_bad,
    relative_costs,
)
from vaglio.runs import RecordedAnswer, RunConfig

REPORTS_DIR = Path("reports")


@dataclass(frozen=True, slots=True)
class JudgeColumn:
    """One judge: its reports by split and its verdicts, for the page and the chart."""

    name: str
    by_split: dict[str, JudgeReport]
    verdicts: dict[str, Verdict]


# --------------------------------------------------------------------- JSON ----


def results_json(config: RunConfig, columns: Sequence[JudgeColumn]) -> str:
    """The numbers behind the page, for a website. No prices, no raw model output."""
    judges: list[dict[str, object]] = []
    for column in columns:
        costs = {
            s: relative_costs([c.by_split[s] for c in columns])[column.name]
            for s in column.by_split
        }
        splits: dict[str, object] = {}
        for split, r in column.by_split.items():
            data = asdict(r)
            for drop in ("cost_usd", "disagreements"):
                data.pop(drop)
            data["relative_cost"] = costs[split]
            splits[split] = data
        judges.append({"name": column.name, "splits": splits})
    tests = [c.by_split["test"] for c in columns]
    payload = {
        "run": {k: v for k, v in asdict(config).items() if k != "note"},
        "best_on_test": best_summary(tests),
        "judges": judges,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


# ---------------------------------------------------------------------- SVG ----

_SVG_STYLE = """
  text { font: 13px -apple-system, Segoe UI, Helvetica, Arial, sans-serif; fill: #1f2328; }
  .muted { fill: #59636e; } .title { font-weight: 600; font-size: 15px; }
  .track { fill: #eaeef2; } .test { fill: #cf222e; } .all { fill: #f2a6ab; }
  .good .test { fill: #1a7f37; } .good .all { fill: #8fd3a5; }
  @media (prefers-color-scheme: dark) {
    text { fill: #e6edf3; } .muted { fill: #9198a1; } .track { fill: #262c36; }
  }
"""


def judges_svg(columns: Sequence[JudgeColumn]) -> str:
    """Horizontal bars: share of bad answers each judge caught, test split and all answers."""
    label_w, bar_w, row_h, top = 300, 320, 46, 58
    width = label_w + bar_w + 90
    height = top + row_h * len(columns) + 28
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Bad answers caught by each LLM judge">',
        f"<style>{_SVG_STYLE}</style>",
        '<text x="0" y="20" class="title">Bad answers caught by each judge</text>',
        '<text x="0" y="40" class="muted">dark bar: test questions (never used to write '
        "the judges) · light bar: all 40</text>",
    ]
    for i, column in enumerate(columns):
        y = top + i * row_h
        test, every = column.by_split["test"], column.by_split["all"]
        good = test.bad_total and test.bad_caught / test.bad_total >= 0.5
        parts.append(f'<g class="{"good" if good else ""}">')
        parts.append(f'<text x="0" y="{y + 15}">{escape(column.name)}</text>')
        for row, (report, css) in enumerate(((test, "test"), (every, "all"))):
            share = report.bad_caught / report.bad_total if report.bad_total else 0.0
            by = y + 4 + row * 14
            parts.append(
                f'<rect class="track" x="{label_w}" y="{by}" width="{bar_w}" height="11" rx="3"/>'
            )
            if share:
                parts.append(
                    f'<rect class="{css}" x="{label_w}" y="{by}" width="{bar_w * share:.1f}" '
                    'height="11" rx="3"/>'
                )
            parts.append(
                f'<text x="{label_w + bar_w + 8}" y="{by + 10}" class="muted">'
                f"{report.bad_caught}/{report.bad_total}</text>"
            )
        parts.append("</g>")
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


# --------------------------------------------------------------------- HTML ----

_CSS = """
:root { --bg:#ffffff; --fg:#1f2328; --muted:#59636e; --line:#d1d9e0; --card:#f6f8fa;
  --bad:#cf222e; --mid:#bf8700; --good:#1a7f37; --none:#8c959f; --accent:#0969da; }
@media (prefers-color-scheme: dark) { :root { --bg:#0d1117; --fg:#e6edf3; --muted:#9198a1;
  --line:#3d444d; --card:#151b23; --bad:#f85149; --mid:#d29922; --good:#3fb950;
  --accent:#4493f8; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg);
  font:15px/1.55 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
main { max-width: 1080px; margin: 0 auto; padding: 32px 16px 64px; }
h1 { font-size: 28px; margin: 0 0 4px; } h2 { font-size: 20px; margin: 40px 0 8px; }
p.lead { color: var(--muted); margin: 0 0 24px; max-width: 720px; }
.kpis { display:grid; grid-template-columns: repeat(auto-fit, minmax(220px,1fr)); gap:12px; }
.kpi { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px; }
.kpi b { display:block; font-size:32px; line-height:1.1; }
.kpi span { color: var(--muted); font-size: 13px; }
.scroll { overflow-x:auto; border:1px solid var(--line); border-radius:10px; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { padding: 8px 10px; border-bottom: 1px solid var(--line); text-align: left;
  vertical-align: top; white-space: nowrap; }
th { background: var(--card); font-weight: 600; }
td.num { font-variant-numeric: tabular-nums; }
.cell { display:inline-block; width:18px; height:18px; border-radius:4px; }
.c-yes { background: var(--good); } .c-partial { background: var(--mid); }
.c-no { background: var(--bad); } .c-none { background: var(--none); opacity: .35; }
.legend span { margin-right: 14px; color: var(--muted); font-size: 13px; }
.legend .cell { vertical-align: -4px; margin-right: 4px; }
details { border:1px solid var(--line); border-radius:8px; padding:8px 12px; margin:6px 0; }
summary { cursor:pointer; font-weight:600; }
details p { margin: 6px 0; white-space: normal; }
details.before { margin-top: 24px; }
details.before > summary { font-size: 17px; }
.muted { color: var(--muted); } a { color: var(--accent); }
.chart svg { max-width: 100%; height: auto; }
tr.best td { background: color-mix(in srgb, var(--good) 14%, transparent); font-weight: 600; }
p.verdict { border-left: 4px solid var(--good); padding: 8px 12px; background: var(--card);
  border-radius: 6px; font-weight: 600; }
"""


def _cell(value: str | None, title: str) -> str:
    css = {"yes": "c-yes", "partial": "c-partial", "no": "c-no"}.get(value or "", "c-none")
    return f'<span class="cell {css}" title="{escape(title)}"></span>'


def _summary(answer: RecordedAnswer, label: Label | Verdict | None) -> str | None:
    """One colour per verdict: yes = approved, partial = a problem, no = rejected."""
    if label is None or (isinstance(label, Verdict) and label.error):
        return None
    values = [getattr(label, f) for f in fields_for(answer)]
    if "no" in values:
        return "no"
    if "partial" in values:
        return "partial"
    return "yes" if all(v == "yes" for v in values) else None


def _labels_text(answer: RecordedAnswer, label: Label | Verdict | None) -> str:
    if label is None:
        return "no label"
    if isinstance(label, Verdict) and label.error:
        return f"no verdict: {label.error}"
    return ", ".join(f"{f}={getattr(label, f)}" for f in fields_for(answer))


def _pct(matched: int, total: int) -> str:
    return f"{matched}/{total}" + (f" ({matched / total:.0%})" if total else "")


def _kappa(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _judges_table(title: str, reports: Sequence[JudgeReport]) -> list[str]:
    """The judges on the test questions, best one highlighted, with the one-line verdict."""
    costs = relative_costs(reports)
    best = best_judge(reports)
    heads = (
        "Judge",
        "Bad caught",
        "False alarms",
        "correct",
        "κ",
        "supported",
        "κ",
        "refusal_ok",
        "No verdict",
        "Time",
        COST_HEADER,
    )
    out = [f"<h2>{escape(title)}</h2>" if title else ""]
    out.append("<div class='scroll'><table><tr>")
    out.append("".join(f"<th>{h}</th>" for h in heads) + "</tr>")
    for r in reports:
        mark = " class='best'" if r is best else ""
        star = "★ " if r is best else ""
        out.append(
            f"<tr{mark}>"
            f"<td>{star}{escape(r.name)}</td><td class='num'>{_pct(r.bad_caught, r.bad_total)}</td>"
            f"<td class='num'>{_pct(r.false_alarms, r.good_total)}</td>"
            f"<td class='num'>{_pct(r.correct.matched, r.correct.total)}</td>"
            f"<td class='num'>{_kappa(r.correct.kappa)}</td>"
            f"<td class='num'>{_pct(r.supported.matched, r.supported.total)}</td>"
            f"<td class='num'>{_kappa(r.supported.kappa)}</td>"
            f"<td class='num'>{_pct(r.refusal_ok.matched, r.refusal_ok.total)}</td>"
            f"<td class='num'>{r.no_verdict}</td><td class='num'>{r.latency_ms / 1000:.0f}s</td>"
            f"<td>{escape(costs[r.name])}</td></tr>"
        )
    out.append("</table></div>")
    summary = best_summary(reports)
    if summary:
        out.append(f"<p class='verdict'>{escape(summary)}</p>")
    return out


def _reviewed_section(
    answers: Sequence[RecordedAnswer],
    reviewed: Mapping[str, Label],
    original: Mapping[str, Label],
    columns: Sequence[JudgeColumn],
) -> list[str]:
    """The labels changed after reading the judges' disagreements: how many judges objected."""
    changed = [
        a
        for a in answers
        if reviewed.get(a.question_id) != original.get(a.question_id)
        and _summary(a, reviewed.get(a.question_id)) != _summary(a, original.get(a.question_id))
    ]
    if not changed:
        return []
    out = [
        "<h2>Labels reviewed after the judges</h2>",
        f"<p>The judges challenged some answers the person had approved. Re-reading them against "
        f"the written criteria (LABELING.md), {len(changed)} labels were corrected. The original "
        "labels stay in the repository, so both measurements can be checked.</p>",
        "<div class='scroll'><table><tr><th>#</th><th>Original</th><th>Reviewed</th>"
        "<th>Judges that objected</th><th>Why</th></tr>",
    ]
    for answer in changed:
        qid = answer.question_id
        objected = sum(
            1
            for c in columns
            if (v := c.verdicts.get(qid)) and not v.error and not approves(v, answer)
        )
        note = reviewed[qid].note.removeprefix("review: ")
        out.append(
            f"<tr><td>{qid}</td><td>{escape(_labels_text(answer, original.get(qid)))}</td>"
            f"<td>{escape(_labels_text(answer, reviewed.get(qid)))}</td>"
            f"<td class='num'>{objected}/{len(columns)}</td>"
            f"<td style='white-space:normal'>{escape(note)}</td></tr>"
        )
    out.append("</table></div>")
    return out


def build_html(
    config: RunConfig,
    columns: Sequence[JudgeColumn],
    answers: Sequence[RecordedAnswer],
    labels: Mapping[str, Label],
    questions: Mapping[str, Question],
    chunks: Mapping[str, Chunk],
    svg: str,
    original: tuple[Sequence[JudgeColumn], Mapping[str, Label]] | None = None,
) -> str:
    """The page. `original`: the same judges and labels before review, shown side by side."""
    lang = config.lang
    tests_all = [c.by_split["test"] for c in columns]
    naive = [r for r in tests_all if r.judge == "naive"]
    t_best = best_judge(tests_all) or tests_all[0]
    t_naive = min(naive, key=lambda r: r.bad_caught) if naive else tests_all[0]
    bad_all = sum(1 for a in answers if a.question_id in labels and is_bad(labels[a.question_id]))
    out: list[str] = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        "<title>Vaglio report</title>",
        f"<style>{_CSS}</style></head><body><main>",
        "<h1>Vaglio: how far can you trust your LLM judge?</h1>",
        "<p class='lead'>A small RAG over the GDPR answered 40 questions. A person labelled every "
        "answer; LLM judges labelled the same answers. Each judge is compared with the person on "
        "the 20 test questions, never used to write or tune a judge.</p>",
        "<div class='kpis'>",
        f"<div class='kpi'><b>{t_naive.bad_caught}/{t_naive.bad_total}</b>"
        "<span>bad answers caught by the naive judge "
        f"({escape(t_naive.name)}), test</span></div>",
        f"<div class='kpi'><b>{t_best.bad_caught}/{t_best.bad_total}</b>"
        f"<span>caught by the best judge ({escape(t_best.name)}), test</span></div>",
        f"<div class='kpi'><b>{bad_all}/{len(answers)}</b>"
        "<span>answers the person marked bad (wrong, unsupported or wrongly refused)</span></div>",
        "</div>",
        "<h2>Bad answers caught</h2>",
        f"<div class='chart'>{svg}</div>",
    ]
    tests = [c.by_split["test"] for c in columns]
    title = "Main result: every judge on the test questions" + (
        " (labels reviewed against LABELING.md)" if original else ""
    )
    out += _judges_table(title, tests)
    out.append(
        "<p class='muted'>Bad caught: answers the person marked bad that the judge did not "
        "approve. False alarms: answers the person found perfect that the judge did not approve. "
        "κ (Cohen's kappa): agreement beyond chance, 0 = no better than chance, 1 = perfect. "
        f"{COST_HEADER}: how much less each judge costs than the most expensive one, from the "
        "tokens it used.</p>"
    )
    if original:
        out.append(
            "<details class='before'><summary>Before the review: the same judges against the "
            "original labels</summary><p class='muted'>Same verdicts, different answer key: "
            "the person's first labels, before the corrections listed below.</p>"
        )
        out += _judges_table("", [c.by_split["test"] for c in original[0]])
        out.append("</details>")
        out += _reviewed_section(answers, labels, original[1], columns)
    # heatmap
    out.append("<h2>Answer by answer</h2><p class='legend'>")
    for css, text in (
        ("c-yes", "approved"),
        ("c-partial", "partial"),
        ("c-no", "rejected"),
        ("c-none", "no verdict"),
    ):
        out.append(f"<span><span class='cell {css}'></span>{text}</span>")
    out.append("</p><div class='scroll'><table><tr><th>#</th><th>split</th><th>Person</th>")
    out.append("".join(f"<th title='{escape(c.name)}'>{i + 1}</th>" for i, c in enumerate(columns)))
    out.append("<th>Question</th></tr>")
    for answer in answers:
        qid = answer.question_id
        q, label = questions[qid], labels.get(qid)
        row = [
            f"<td>{qid}</td><td>{q.split}</td>",
            f"<td>{_cell(_summary(answer, label), 'person: ' + _labels_text(answer, label))}</td>",
        ]
        for c in columns:
            v = c.verdicts.get(qid)
            title = f"{c.name}: {_labels_text(answer, v)}" + (
                f" — {v.rationale}" if v and v.rationale else ""
            )
            row.append(f"<td>{_cell(_summary(answer, v), title)}</td>")
        row.append(f"<td class='muted'>{escape(q.text(lang))}</td>")
        out.append("<tr>" + "".join(row) + "</tr>")
    out.append(
        "</table></div><p class='muted'>Judges: "
        + " · ".join(f"{i + 1} = {escape(c.name)}" for i, c in enumerate(columns))
        + "</p>"
    )
    # details of bad answers
    out.append("<h2>The answers the person marked bad</h2>")
    for answer in answers:
        label = labels.get(answer.question_id)
        if label is None or not is_bad(label):
            continue
        q = questions[answer.question_id]
        sources = ", ".join(chunks[cid].label for cid in answer.excerpts if cid in chunks)
        caught = [
            c.name
            for c in columns
            if (v := c.verdicts.get(answer.question_id)) and not v.error and not approves(v, answer)
        ]
        out.append(
            f"<details><summary>{answer.question_id} · {escape(q.text(lang))}</summary>"
            f"<p><b>Bot answer:</b> {escape(answer.text)}</p>"
            f"<p><b>Expected:</b> {escape(q.expected(lang))}</p>"
            f"<p class='muted'>Excerpts the bot saw: {escape(sources)}</p>"
            f"<p><b>Person:</b> {escape(_labels_text(answer, label))}"
            + (f" — {escape(label.note)}" if label.note else "")
            + "</p>"
            f"<p><b>Caught by:</b> {escape(', '.join(caught) or 'no judge')}</p></details>"
        )
    # method
    out.append(
        "<h2>Method and limits</h2>"
        f"<p>Bot: {escape(config.model)}, {escape(config.retriever)} retrieval, k={config.k}, "
        f"prompt {escape(config.prompt_version)}, language {escape(lang)}. Answers are frozen: "
        "every judge labels the same text the person labelled.</p>"
        "<p>Few bad answers: a difference of one or two answers between judges is noise, so "
        "counts are shown next to every percentage. The labelling criteria (LABELING.md) were "
        "written after reading all labels; the judge prompts quote no question and hold no "
        "examples.</p>"
        "<p class='muted'>Generated by <code>vaglio report --html</code>.</p>"
        "</main></body></html>"
    )
    return "\n".join(out) + "\n"
