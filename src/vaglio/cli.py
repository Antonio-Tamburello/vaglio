"""The `vaglio` command line. Thin on purpose: parsing and printing only.

Every command builds what it needs from `vaglio.*` modules and prints the result;
the logic lives in those modules, where the tests reach it without a terminal.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from vaglio import corpus
from vaglio.answer import answer_question
from vaglio.corpus import Chunk, Lang
from vaglio.labels import (
    HUMAN_LABELS,
    Field,
    Label,
    check,
    fields_for,
    load_labels,
    missing,
    progress,
    save_labels,
)
from vaglio.llm import LLMError, build_embedder, build_generator
from vaglio.questions import QUESTIONS_PATH, Question, load_questions, unresolved_sources
from vaglio.retrieval import BM25Retriever, DenseRetriever, HybridRetriever, Retriever
from vaglio.runs import (
    RUNS_DIR,
    SOURCE_IMPORTED,
    RecordedAnswer,
    RunConfig,
    TranscriptMismatchError,
    import_transcript,
    load_run,
    parse_transcript,
    save_run,
)
from vaglio.settings import Settings, get_settings

app = typer.Typer(
    help="Vaglio: how far can you trust your LLM judge?",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()

CORPUS_DIR = Path("corpus")
DEFAULT_EMBEDDER = "ollama:nomic-embed-text"


class Language(StrEnum):
    EN = "en"
    IT = "it"


class RetrieverName(StrEnum):
    BM25 = "bm25"
    DENSE = "dense"
    HYBRID = "hybrid"


def _fail(message: str) -> typer.Exit:
    console.print(f"[red]{escape(message)}[/]")
    return typer.Exit(1)


def _load_chunks(lang: Language) -> list[Chunk]:
    try:
        return corpus.load(corpus.corpus_path(CORPUS_DIR, _lang(lang)))
    except FileNotFoundError as error:
        raise _fail(str(error)) from error


def _lang(lang: Language) -> Lang:
    """From the CLI option to the corpus type (typer needs an Enum, the corpus a Literal)."""
    return "en" if lang is Language.EN else "it"


def make_retriever(
    name: RetrieverName, chunks: list[Chunk], embedder_spec: str, settings: Settings
) -> Retriever:
    """Build the retriever by name. Dense and hybrid embed the corpus once, then cache."""
    if name is RetrieverName.BM25:
        return BM25Retriever(chunks)
    embedder = build_embedder(embedder_spec, settings)
    with console.status(f"embedding the corpus with {embedder_spec} (cached after the first run)"):
        dense = DenseRetriever(chunks, embedder, settings.data_dir / "index")
    if name is RetrieverName.DENSE:
        return dense
    return HybridRetriever([BM25Retriever(chunks), dense])


@app.command()
def ingest(
    lang: list[Language] = typer.Option(
        [Language.EN, Language.IT], "--lang", "-l", help="Languages to ingest."
    ),
    refresh: bool = typer.Option(False, help="Download again even if a copy is present."),
) -> None:
    """Download the GDPR from the EU Publications Office and split it into chunks."""
    settings = get_settings()
    for language in lang:
        code = _lang(language)
        raw = settings.data_dir / "raw" / f"{corpus.DOCUMENT}-{code}.html"
        if refresh or not raw.exists():
            with console.status(f"downloading the GDPR ({code})"):
                try:
                    corpus.download(code, raw)
                except OSError as error:
                    raise _fail(f"download failed ({error}). Check your connection.") from error
        chunks = corpus.parse(raw.read_bytes(), code)
        target = corpus.corpus_path(CORPUS_DIR, code)
        count = corpus.save(chunks, target)
        articles = len({c.number for c in chunks if c.kind == "article"})
        recitals = sum(1 for c in chunks if c.kind == "recital")
        console.print(
            f"[green]{code}[/]: {count} chunks ({articles} articles, {recitals} recitals) "
            f"-> {target}"
        )


@app.command()
def search(
    query: str = typer.Argument(..., help="What to look for."),
    lang: Language = typer.Option(Language.EN, "--lang", "-l"),
    retriever: RetrieverName = typer.Option(RetrieverName.BM25, "--retriever", "-r"),
    embedder: str = typer.Option(DEFAULT_EMBEDDER, "--embedder", "-e", help="provider:model"),
    k: int = typer.Option(5, "-k", min=1, max=50, help="How many results."),
) -> None:
    """Show what the retriever finds, without asking any model."""
    settings = get_settings()
    chunks = _load_chunks(lang)
    try:
        engine = make_retriever(retriever, chunks, embedder, settings)
        hits = engine.search(query, k)
    except LLMError as error:
        raise _fail(str(error)) from error
    table = Table(title=f"{retriever.value} · {lang.value}")
    table.add_column("#", justify="right")
    table.add_column("where")
    table.add_column("score", justify="right")
    table.add_column("text")
    for hit in hits:
        preview = hit.chunk.text.replace("\n", " ")[:110]
        table.add_row(str(hit.rank), hit.chunk.label, f"{hit.score:.3f}", escape(preview))
    console.print(table if hits else "[yellow]nothing found[/]")


@app.command()
def ask(
    question: str = typer.Argument(..., help="The question, in the corpus language."),
    model: str = typer.Option(..., "--model", "-m", help="provider:model that writes the answer"),
    lang: Language = typer.Option(Language.EN, "--lang", "-l"),
    retriever: RetrieverName = typer.Option(RetrieverName.HYBRID, "--retriever", "-r"),
    embedder: str = typer.Option(DEFAULT_EMBEDDER, "--embedder", "-e", help="provider:model"),
    k: int = typer.Option(5, "-k", min=1, max=20, help="How many excerpts the model sees."),
    prompt: str = typer.Option("v1", help="Prompt version: prompts/answer-<version>.md"),
    show_excerpts: bool = typer.Option(False, "--show-excerpts", help="Print what it read."),
) -> None:
    """Answer one question with citations, or say the documents do not contain it."""
    settings = get_settings()
    chunks = _load_chunks(lang)
    try:
        engine = make_retriever(retriever, chunks, embedder, settings)
        generator = build_generator(model, settings)
        with console.status(f"asking {model}"):
            result = answer_question(
                question,
                retriever=engine,
                generator=generator,
                lang=_lang(lang),
                k=k,
                prompt_version=prompt,
            )
    except (LLMError, FileNotFoundError) as error:
        raise _fail(str(error)) from error

    if show_excerpts:
        for n, hit in enumerate(result.hits, start=1):
            console.print(f"[dim][{n}] {escape(hit.chunk.label)}[/]")
    style = "yellow" if result.refused else "bold"
    console.print(f"\n[{style}]{escape(result.text)}[/]\n")
    if result.cited:
        sources = ", ".join(f"[{n}] {result.hits[n - 1].chunk.label}" for n in result.cited)
        console.print(f"[dim]sources: {escape(sources)}[/]")
    if result.invalid_citations:
        console.print(
            f"[red]citations to excerpts that do not exist: {result.invalid_citations}[/]"
        )
    if result.stats:
        cost = result.stats.cost_usd
        cost_text = "unknown cost" if cost is None else f"${cost:.5f}"
        usage = result.stats.usage
        console.print(
            f"[dim]{result.stats.provider}:{result.stats.model} · "
            f"{usage.input_tokens} in / {usage.output_tokens} out tokens · "
            f"{result.stats.latency_ms / 1000:.1f}s · {cost_text}[/]"
        )


@app.command()
def questions(
    path: Path = typer.Option(QUESTIONS_PATH, "--path", "-p", help="The questions file."),
) -> None:
    """Check the golden questions and show how they are split between dev and test."""
    try:
        items = load_questions(path)
    except (FileNotFoundError, ValueError) as error:
        raise _fail(str(error)) from error
    table = Table(title=f"{len(items)} questions ({path.name})")
    table.add_column("type")
    table.add_column("dev", justify="right")
    table.add_column("test", justify="right")
    for kind in ("single", "multi", "refuse"):
        dev = sum(1 for q in items if q.type == kind and q.split == "dev")
        test = sum(1 for q in items if q.type == kind and q.split == "test")
        table.add_row(kind, str(dev), str(test))
    console.print(table)
    problems = unresolved_sources(items, _load_chunks(Language.EN))
    if problems:
        raise _fail("gold sources not found in the corpus: " + "; ".join(problems))
    console.print("[green]every gold source points at the corpus[/]")


@app.command("import-answers")
def import_answers(
    transcripts: list[Path] = typer.Argument(..., help="Terminal output of `vaglio ask`."),
    run: str = typer.Option(..., "--run", help="Name of the run: runs/<run>/"),
    model: str | None = typer.Option(
        None, "--model", "-m", help="provider:model; read from the transcripts if omitted"
    ),
    lang: Language = typer.Option(Language.EN, "--lang", "-l"),
    retriever: RetrieverName = typer.Option(RetrieverName.HYBRID, "--retriever", "-r"),
    embedder: str = typer.Option(DEFAULT_EMBEDDER, "--embedder", "-e", help="provider:model"),
    k: int = typer.Option(5, "-k", min=1, max=20, help="Excerpts the model saw."),
    prompt: str = typer.Option("v1", help="Prompt version the answers were written with."),
    questions_path: Path = typer.Option(QUESTIONS_PATH, "--questions", help="Questions file."),
    force: bool = typer.Option(False, help="Overwrite the run if it exists."),
) -> None:
    """Freeze answers that were labelled from terminal output into runs/<run>/."""
    target = RUNS_DIR / run
    if target.exists() and not force:
        raise _fail(f"{target} already exists: answers are frozen. Use --force to replace it.")
    try:
        items = load_questions(questions_path)
        entries = [e for path in transcripts for e in parse_transcript(path.read_text("utf-8"))]
    except (FileNotFoundError, ValueError) as error:
        raise _fail(str(error)) from error
    models = {e.model for e in entries if e.model}
    if model is None:
        if len(models) != 1:
            raise _fail(f"cannot tell the model from the transcripts ({models}): pass --model")
        model = models.pop()
    elif models - {model}:
        raise _fail(f"the transcripts were written by {models}, not {model}")
    chunks = _load_chunks(lang)
    try:
        engine = make_retriever(retriever, chunks, embedder, settings=get_settings())
        answers = import_transcript(entries, items, engine, k=k, lang=_lang(lang))
    except (TranscriptMismatchError, ValueError, LLMError) as error:
        raise _fail(str(error)) from error
    config = RunConfig(
        name=run,
        model=model,
        retriever=retriever.value,
        embedder=None if retriever is RetrieverName.BM25 else embedder,
        k=k,
        lang=_lang(lang),
        prompt_version=prompt,
        source=SOURCE_IMPORTED,
    )
    count = save_run(target, config, answers)
    missing = [q.id for q in items if q.id not in {a.question_id for a in answers}]
    refused = sum(1 for a in answers if a.refused)
    console.print(f"[green]{count} answers[/] ({refused} refusals) -> {target}")
    if missing:
        console.print(f"[yellow]no answer for: {', '.join(missing)}[/]")


_CHOICES: dict[Field, tuple[str, ...]] = {
    "correct": ("yes", "partial", "no"),
    "supported": ("yes", "no"),
    "refusal_ok": ("yes", "no"),
}
_EXCERPT_PREVIEW = 700


def _ask_choice(field: Field, current: str | None) -> str:
    """Ask until the answer is one of the allowed values. Enter keeps the current one."""
    choices = _CHOICES[field]
    while True:
        value = typer.prompt(f"{field} [{'/'.join(choices)}]", default=current or "")
        value = value.strip().lower()
        if value in choices:
            return value
        console.print(f"[red]type one of: {', '.join(choices)}[/]")


def _default_run() -> str:
    runs = sorted(p.name for p in RUNS_DIR.iterdir() if p.is_dir()) if RUNS_DIR.exists() else []
    if len(runs) != 1:
        raise _fail(f"choose a run with --run ({', '.join(runs) or 'none in runs/'})")
    return runs[0]


def _show_for_labelling(
    position: str,
    question: Question,
    answer: RecordedAnswer,
    chunks: dict[str, Chunk],
    label: Label | None,
    full: bool,
) -> None:
    console.rule(f"[bold]{question.id}[/] · {question.type} · {question.split} · {position}")
    console.print(f"[bold]Question[/]  {escape(question.question)}")
    console.print(f"[bold]Expected[/]  {escape(question.expected_en)}")
    for n, chunk_id in enumerate(answer.excerpts, start=1):
        chunk = chunks[chunk_id]
        gold = any(ref.matches(chunk) for ref in question.gold_sources)
        text = chunk.text if full else chunk.text[:_EXCERPT_PREVIEW]
        more = "" if full or len(chunk.text) <= _EXCERPT_PREVIEW else " [dim]…(--full)[/]"
        cited = " [cyan]cited[/]" if n in answer.cited else ""
        title = f"[{n}] {chunk.label}" + (" ★ gold" if gold else "")
        console.print(Panel(escape(text) + more, title=escape(title) + cited, title_align="left"))
    style = "yellow" if answer.refused else "bold"
    console.print(Panel(f"[{style}]{escape(answer.text)}[/]", title="Answer", title_align="left"))
    if answer.invalid_citations:
        console.print(f"[red]cites excerpts that do not exist: {answer.invalid_citations}[/]")
    if label is not None:
        current = {f: getattr(label, f) for f in fields_for(answer)}
        console.print(f"[dim]current: {current} note: {escape(label.note) or '-'}[/]")


@app.command()
def label(
    question_ids: list[str] | None = typer.Argument(None, help="Only these questions: q21 q25"),
    run: str | None = typer.Option(None, "--run", help="runs/<run>/ (default: the only run)"),
    only_missing: bool = typer.Option(
        False, "--only-missing", help="Skip answers already labelled, ask only what is missing."
    ),
    full: bool = typer.Option(False, "--full", help="Show the excerpts in full."),
    questions_path: Path = typer.Option(QUESTIONS_PATH, "--questions", help="Questions file."),
) -> None:
    """Label the answers of a run by hand. Saved after every answer: stop any time with Ctrl+C."""
    folder = RUNS_DIR / (run or _default_run())
    try:
        config, answers = load_run(folder)
        questions = {q.id: q for q in load_questions(questions_path)}
        labels = load_labels(folder / HUMAN_LABELS)
        by_id = {a.question_id: a for a in answers}
        for existing in labels.values():
            if existing.question_id not in by_id:
                raise ValueError(f"label for {existing.question_id}, which has no answer")
            check(existing, by_id[existing.question_id])
    except (FileNotFoundError, ValueError) as error:
        raise _fail(str(error)) from error
    chunks = {c.id: c for c in _load_chunks(Language(config.lang))}
    if question_ids:
        unknown = sorted(set(question_ids) - {a.question_id for a in answers})
        if unknown:
            raise _fail(f"not in {folder}: {', '.join(unknown)}")
        answers = [a for a in answers if a.question_id in question_ids]
    todo = [a for a in answers if not only_missing or missing(labels.get(a.question_id), a)]
    for position, answer in enumerate(todo, start=1):
        current = labels.get(answer.question_id) or Label(answer.question_id)
        _show_for_labelling(
            f"{position}/{len(todo)}",
            questions[answer.question_id],
            answer,
            chunks,
            labels.get(answer.question_id),
            full,
        )
        asked = missing(current, answer) if only_missing else list(fields_for(answer))
        for field in asked:
            current = current.with_value(field, _ask_choice(field, getattr(current, field)))
        note = typer.prompt("note (Enter to keep)", default=current.note, show_default=False)
        labels[answer.question_id] = Label(
            current.question_id, current.correct, current.supported, current.refusal_ok, note
        )
        save_labels(folder / HUMAN_LABELS, labels)
    done, total = progress(labels, load_run(folder)[1])
    console.print(f"[green]{done}/{total} answers fully labelled[/] -> {folder / HUMAN_LABELS}")


if __name__ == "__main__":
    app()
