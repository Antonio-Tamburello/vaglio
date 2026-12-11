"""The command line, end to end, offline: local XHTML, BM25 and the fake model."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from vaglio import corpus
from vaglio.cli import app
from vaglio.judges import load_verdicts
from vaglio.labels import Label, load_labels, save_labels
from vaglio.runs import RecordedAnswer, RunConfig, load_run, save_run

runner = CliRunner()


@pytest.fixture
def ingested(mini_xhtml: bytes) -> None:
    """A downloaded copy is already in data/raw, so `ingest` needs no network."""
    raw = Path("data/raw")
    raw.mkdir(parents=True)
    (raw / "gdpr-en.html").write_bytes(mini_xhtml)
    result = runner.invoke(app, ["ingest", "--lang", "en"])
    assert result.exit_code == 0, result.output


def test_ingest_writes_the_corpus_and_reports_counts(ingested: None) -> None:
    chunks = corpus.load(Path("corpus/gdpr-en.jsonl"))

    assert len(chunks) == 5


def test_search_shows_the_best_chunk(ingested: None) -> None:
    result = runner.invoke(app, ["search", "refuse visitors storm", "-r", "bm25", "-k", "2"])

    assert result.exit_code == 0, result.output
    assert "Article 1(2)" in result.output


def test_ask_with_the_fake_model_prints_an_answer_and_its_cost(ingested: None) -> None:
    result = runner.invoke(app, ["ask", "refuse visitors?", "-m", "fake", "-r", "bm25"])

    assert result.exit_code == 0, result.output
    assert "Fake answer" in result.output
    assert "$0.00000" in result.output


def test_ask_before_ingest_says_what_to_run() -> None:
    result = runner.invoke(app, ["ask", "anything", "-m", "fake", "-r", "bm25"])

    assert result.exit_code == 1
    assert "vaglio ingest" in result.output


def test_a_wrong_model_spec_is_a_clear_error(ingested: None) -> None:
    result = runner.invoke(app, ["ask", "lamp", "-m", "ollama", "-r", "bm25"])

    assert result.exit_code == 1
    assert "ollama:<model>" in result.output


def test_questions_shows_the_split_and_checks_gold_sources(ingested: None) -> None:
    Path("q.jsonl").write_text(
        '{"id": "q01", "type": "single", "split": "dev", "question": "Refuse?", '
        '"question_it": "Rifiutare?", '
        '"expected_en": "Yes.", "expected_it": "S\u00ec.", "gold_sources": ["Article 1(2)"]}\n',
        encoding="utf-8",
    )

    result = runner.invoke(app, ["questions", "--path", "q.jsonl"])

    assert result.exit_code == 0, result.output
    assert "1 questions" in result.output
    assert "every gold source points at the corpus" in result.output


def test_questions_fails_on_a_source_missing_from_the_corpus(ingested: None) -> None:
    Path("q.jsonl").write_text(
        '{"id": "q01", "type": "single", "split": "dev", "question": "Refuse?", '
        '"question_it": "Rifiutare?", '
        '"expected_en": "Yes.", "expected_it": "S\u00ec.", "gold_sources": ["Article 9(9)"]}\n',
        encoding="utf-8",
    )

    result = runner.invoke(app, ["questions", "--path", "q.jsonl"])

    assert result.exit_code == 1
    assert "q01: Article 9(9)" in result.output


def _keeper_questions() -> Path:
    path = Path("q.jsonl")
    path.write_text(
        '{"id": "q01", "type": "single", "split": "dev", '
        '"question": "May the keeper refuse visitors in a storm?", '
        '"question_it": "Il guardiano pu\\u00f2 rifiutare i visitatori?", '
        '"expected_en": "Yes.", "expected_it": "S\u00ec.", "gold_sources": ["Article 1(2)"]}\n',
        encoding="utf-8",
    )
    return path


def _bm25_labels(query: str, k: int) -> list[str]:
    from vaglio.retrieval import BM25Retriever

    chunks = corpus.load(Path("corpus/gdpr-en.jsonl"))
    return [hit.chunk.label for hit in BM25Retriever(chunks).search(query, k)]


def test_import_answers_freezes_a_transcript_into_a_run(ingested: None) -> None:
    question = "May the keeper refuse visitors in a storm?"
    excerpts = "\n".join(
        f"[{n}] {label}" for n, label in enumerate(_bm25_labels(question, 2), start=1)
    )
    Path("t.txt").write_text(
        f"=== {question}\n{excerpts}\n\nYes [1].\n\n"
        "fake:echo \u00b7 10 in / 2 out tokens \u00b7 0.1s \u00b7 $0.00000\n",
        encoding="utf-8",
    )
    args = ["import-answers", "t.txt", "--run", "base", "-r", "bm25", "-k", "2"]

    result = runner.invoke(app, [*args, "--questions", str(_keeper_questions())])

    assert result.exit_code == 0, result.output
    assert "1 answers" in result.output
    config, answers = load_run(Path("runs/base"))
    assert config.model == "fake:echo"
    assert answers[0].cited == [1]


def test_import_answers_refuses_to_overwrite_a_run(ingested: None) -> None:
    Path("runs/base").mkdir(parents=True)

    result = runner.invoke(app, ["import-answers", "t.txt", "--run", "base", "-m", "fake"])

    assert result.exit_code == 1
    assert "already exists" in result.output


def test_import_answers_stops_on_excerpts_that_do_not_match(ingested: None) -> None:
    Path("t.txt").write_text(
        "=== May the keeper refuse visitors in a storm?\n[1] Recital 2\n[2] Recital 1\n\n"
        "Yes [1].\n",
        encoding="utf-8",
    )
    args = ["import-answers", "t.txt", "--run", "base", "-m", "fake", "-r", "bm25", "-k", "2"]

    result = runner.invoke(app, [*args, "--questions", str(_keeper_questions())])

    assert result.exit_code == 1
    assert "the transcript shows" in result.output
    assert not Path("runs/base").exists()


@pytest.fixture
def labelled_run(ingested: None) -> Path:
    """A run with one answer and one refusal over the mini corpus; q01 is half labelled."""
    _keeper_questions()
    with Path("q.jsonl").open("a", encoding="utf-8") as out:
        out.write(
            '{"id": "q02", "type": "refuse", "split": "test", "question": "Parking fines?", '
            '"question_it": "Multe?", '
            '"expected_en": "Refusal.", "expected_it": "Rifiuto.", "gold_sources": []}\n'
        )
    folder = Path("runs/base")
    config = RunConfig("base", "fake", "bm25", None, 2, "en", "v1")
    save_run(
        folder,
        config,
        [
            RecordedAnswer("q01", "Yes [1].", False, ["en:art1:1", "en:rct1"], cited=[1]),
            RecordedAnswer("q02", "The documents do not contain it.", True, ["en:rct2"]),
        ],
    )
    save_labels(folder / "labels-human.jsonl", {"q01": Label("q01", correct="partial")})
    return folder


def test_label_only_missing_asks_only_what_is_empty(labelled_run: Path) -> None:
    # q01: supported, note; q02: refusal_ok (after one invalid try), note
    keys = "yes\nshort but right\nmaybe\nyes\n\n"
    args = ["label", "--only-missing", "--questions", "q.jsonl"]

    result = runner.invoke(app, args, input=keys)

    assert result.exit_code == 0, result.output
    assert "Article 1(2) ★ gold" in result.output
    assert "type one of: yes, no" in result.output
    assert "2/2 answers fully labelled" in result.output
    assert load_labels(labelled_run / "labels-human.jsonl") == {
        "q01": Label("q01", correct="partial", supported="yes", note="short but right"),
        "q02": Label("q02", refusal_ok="yes"),
    }


def test_label_one_question_keeps_values_on_enter(labelled_run: Path) -> None:
    result = runner.invoke(app, ["label", "q01", "--questions", "q.jsonl"], input="\nno\n\n")

    assert result.exit_code == 0, result.output
    labels = load_labels(labelled_run / "labels-human.jsonl")
    assert labels["q01"] == Label("q01", correct="partial", supported="no")
    assert "1/2 answers fully labelled" in result.output


def test_label_rejects_an_unknown_question(labelled_run: Path) -> None:
    result = runner.invoke(app, ["label", "q99", "--questions", "q.jsonl"])

    assert result.exit_code == 1
    assert "q99" in result.output


def test_label_refuses_a_file_with_labels_that_do_not_apply(labelled_run: Path) -> None:
    save_labels(labelled_run / "labels-human.jsonl", {"q02": Label("q02", correct="no")})

    result = runner.invoke(app, ["label", "--questions", "q.jsonl"])

    assert result.exit_code == 1
    assert "correct does not apply to a refusal" in result.output


def test_judge_labels_the_answers_of_a_split_and_resumes(
    labelled_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Path("prompts").mkdir()
    Path("prompts/judge-naive-v1.md").write_text("Judge: {answer}", encoding="utf-8")
    replies = iter(
        [
            '{"correct": "yes", "supported": "no", "rationale": "adds a fact"}',
            "not json",
            '{"refusal_ok": "yes", "rationale": "not in the law"}',
        ]
    )

    class Scripted:
        provider = "scripted"
        model = "judge"

        def generate(self, messages: object, *, max_tokens: int = 1024, temperature: float = 0.0):
            from vaglio.llm import CallStats, Generation, Usage

            return Generation(next(replies), CallStats("s", "j", Usage(10, 5), 100.0, 0.0))

    monkeypatch.setattr("vaglio.cli.build_generator", lambda spec, settings: Scripted())
    args = ["judge", "-m", "scripted:judge", "--split", "all", "--questions", "q.jsonl"]

    first = runner.invoke(app, args)

    assert first.exit_code == 0, first.output
    assert "q01 correct=yes supported=no" in first.output
    assert "no verdict for q02" in first.output

    second = runner.invoke(app, args)  # only q02, the failed one, is judged again

    assert "1 answers to judge" in second.output
    assert "2 verdicts" in second.output
    saved = load_verdicts(labelled_run / "judgments-naive-v1-scripted-judge.jsonl")
    assert saved["q02"].refusal_ok == "yes"


def test_judge_refuses_a_prompt_still_to_write(labelled_run: Path) -> None:
    Path("prompts").mkdir()
    Path("prompts/judge-naive-v1.md").write_text("TODO (owner): {answer}", encoding="utf-8")

    result = runner.invoke(app, ["judge", "-m", "fake", "--questions", "q.jsonl"])

    assert result.exit_code == 1
    assert "TODO (owner)" in result.output


def test_generate_answers_every_question_into_a_new_run(ingested: None) -> None:
    args = ["generate", "--run", "new", "-m", "fake", "-r", "bm25", "-k", "2"]

    result = runner.invoke(app, [*args, "--questions", str(_keeper_questions())])

    assert result.exit_code == 0, result.output
    assert "1 answers" in result.output
    config, answers = load_run(Path("runs/new"))
    assert (config.model, config.lang, config.source) == ("fake", "en", "generated")
    assert answers[0].question_id == "q01"
    assert answers[0].text.startswith("Fake answer")
    assert len(answers[0].excerpts) == 2


def test_generate_never_overwrites_and_resume_skips_what_is_done(ingested: None) -> None:
    questions = str(_keeper_questions())
    args = ["generate", "--run", "new", "-m", "fake", "-r", "bm25", "-k", "2"]
    runner.invoke(app, [*args, "--questions", questions])

    again = runner.invoke(app, [*args, "--questions", questions])
    resumed = runner.invoke(app, [*args, "--resume", "--questions", questions])

    assert again.exit_code == 1
    assert "already exists" in again.output
    assert resumed.exit_code == 0, resumed.output
    assert "0 questions to answer" in resumed.output
    assert len(load_run(Path("runs/new"))[1]) == 1


def test_generate_resume_refuses_other_settings(ingested: None) -> None:
    questions = str(_keeper_questions())
    base = ["generate", "--run", "new", "-m", "fake", "-r", "bm25"]
    runner.invoke(app, [*base, "-k", "2", "--questions", questions])

    result = runner.invoke(app, [*base, "-k", "3", "--resume", "--questions", questions])

    assert result.exit_code == 1
    assert "other settings" in result.output


def test_report_compares_each_judge_with_the_human_labels(labelled_run: Path) -> None:
    from vaglio.judges import Verdict, save_verdicts

    save_labels(
        labelled_run / "labels-human.jsonl",
        {
            "q01": Label("q01", correct="no", supported="no"),
            "q02": Label("q02", refusal_ok="yes"),
        },
    )
    save_verdicts(
        labelled_run / "judgments-naive-v1-fake.jsonl",
        {
            "q01": Verdict("q01", "naive", "fake", "v1", correct="yes", supported="yes"),
            "q02": Verdict("q02", "naive", "fake", "v1", refusal_ok="yes"),
        },
    )

    table = runner.invoke(app, ["report", "--split", "all", "--questions", "q.jsonl"])
    markdown = runner.invoke(
        app, ["report", "--split", "all", "--markdown", "--details", "--questions", "q.jsonl"]
    )

    assert table.exit_code == 0, table.output
    assert "0/1" in table.output  # the one bad answer was approved
    assert "| **★ naive-v1 · fake** | 0/1 (0%) |" in markdown.output


def test_report_needs_labels_and_a_judge(labelled_run: Path) -> None:
    result = runner.invoke(app, ["report", "--questions", "q.jsonl"])

    assert result.exit_code == 1
    assert "at least one judge" in result.output


def test_html_report_prices_judges_from_their_tokens(
    labelled_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from vaglio.judges import Verdict, save_verdicts

    Path("pricing.json").write_text('{"anthropic/a": {"input": 1.0, "output": 1.0}}')
    save_labels(
        labelled_run / "labels-human.jsonl",
        {"q01": Label("q01", correct="no", supported="no"), "q02": Label("q02", refusal_ok="yes")},
    )
    for name, tokens in (("a", 1000), ("ollama-m", 10)):
        model = "anthropic:a" if name == "a" else "ollama:m"
        save_verdicts(
            labelled_run / f"judgments-naive-v1-{name}.jsonl",
            {
                q: Verdict(
                    q,
                    "naive",
                    model,
                    "v1",
                    correct="no",
                    supported="no",
                    refusal_ok="yes" if q == "q02" else None,
                    input_tokens=tokens,
                    output_tokens=tokens,
                )
                for q in ("q01", "q02")
            },
        )

    result = runner.invoke(app, ["report", "--html", "--questions", "q.jsonl"])

    assert result.exit_code == 0, result.output
    data = json.loads(Path("reports/results.json").read_text())
    costs = {j["name"]: j["splits"]["all"]["relative_cost"] for j in data["judges"]}
    assert costs == {
        "naive-v1 · anthropic:a": "most expensive",
        "naive-v1 · ollama:m": "free (local)",
    }


def test_report_uses_reviewed_labels_and_shows_the_original_ones(labelled_run: Path) -> None:
    from vaglio.judges import Verdict, save_verdicts

    original = {
        "q01": Label("q01", correct="yes", supported="yes"),
        "q02": Label("q02", refusal_ok="yes"),
    }
    reviewed = {
        **original,
        "q01": Label("q01", correct="partial", supported="yes", note="review: misses a key point"),
    }
    save_labels(labelled_run / "labels-human.jsonl", original)
    save_labels(labelled_run / "labels-human-reviewed.jsonl", reviewed)
    save_verdicts(
        labelled_run / "judgments-naive-v1-fake.jsonl",
        {
            "q01": Verdict("q01", "naive", "fake", "v1", correct="partial", supported="yes"),
            "q02": Verdict("q02", "naive", "fake", "v1", refusal_ok="yes"),
        },
    )

    table = runner.invoke(app, ["report", "-s", "all", "--questions", "q.jsonl"])
    original_table = runner.invoke(
        app, ["report", "-s", "all", "--labels", "original", "--questions", "q.jsonl"]
    )
    page = runner.invoke(app, ["report", "--html", "--questions", "q.jsonl"])

    assert "reviewed labels" in table.output
    assert "original labels" in original_table.output
    assert page.exit_code == 0, page.output
    html = Path("reports/index.html").read_text()
    assert "Labels reviewed after the judges" in html
    assert "misses a key point" in html
    assert "Before the review: the same judges against the original labels" in html
