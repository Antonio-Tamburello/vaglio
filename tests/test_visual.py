"""The visual report: SVG chart, HTML page, JSON for a website, saved retrieval results."""

import json
from dataclasses import replace

from test_report import ANSWERS, LABELS, QUESTIONS, VERDICTS

from vaglio.judges import Verdict
from vaglio.report import judge_report, judge_sort_key
from vaglio.runs import RunConfig
from vaglio.visual import (
    JudgeColumn,
    build_html,
    judges_svg,
    results_json,
)

CONFIG = RunConfig("base", "fake", "bm25", None, 5, "en", "v1")


def _column(verdicts: dict[str, Verdict]) -> JudgeColumn:
    by_split = {
        "dev": judge_report(ANSWERS, LABELS, verdicts, QUESTIONS, "dev"),
        "test": judge_report(ANSWERS, LABELS, verdicts, QUESTIONS, "test"),
        "all": judge_report(ANSWERS, LABELS, verdicts, QUESTIONS),
    }
    return JudgeColumn(by_split["all"].name, by_split, verdicts)


def test_svg_shows_each_judge_with_its_counts() -> None:
    svg = judges_svg([_column(VERDICTS)])

    assert svg.startswith("<svg")
    assert "naive-v1 · fake" in svg
    assert "1/3" in svg  # all answers: one of three bad answers caught
    assert "prefers-color-scheme: dark" in svg


def test_html_holds_kpis_table_heatmap_and_bad_answers() -> None:
    page = build_html(CONFIG, [_column(VERDICTS)], ANSWERS, LABELS, QUESTIONS, {}, "<svg/>")

    assert page.startswith("<!doctype html>")
    assert "bad answers caught by the naive judge" in page
    assert page.count("<tr><td>q0") == 5  # one heatmap row per answer
    assert "q02 · Q?" in page  # a bad answer, with its details
    assert "<script" not in page


def test_html_escapes_text_from_models() -> None:
    hostile = {
        **VERDICTS,
        "q01": Verdict(
            "q01",
            "naive",
            "fake",
            "v1",
            correct="yes",
            supported="yes",
            rationale="<script>x</script>",
        ),
    }
    page = build_html(CONFIG, [_column(hostile)], ANSWERS, LABELS, QUESTIONS, {}, "")

    assert "<script>x" not in page
    assert "&lt;script&gt;x" in page


def test_results_json_has_no_prices_and_no_raw_output() -> None:
    data = json.loads(results_json(CONFIG, [_column(VERDICTS)]))

    test = data["judges"][0]["splits"]["test"]
    assert "cost_usd" not in test
    assert test["relative_cost"] == "unknown"
    assert "raw" not in json.dumps(data)


def test_judges_are_ordered_naive_then_calibrated() -> None:
    calibrated = _column({k: replace(v, judge="calibrated") for k, v in VERDICTS.items()})
    naive = _column(VERDICTS)

    ordered = sorted([calibrated, naive], key=lambda c: judge_sort_key(c.by_split["all"]))

    assert [c.by_split["all"].judge for c in ordered] == ["naive", "calibrated"]
