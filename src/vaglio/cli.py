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
from rich.table import Table

from vaglio import corpus
from vaglio.answer import answer_question
from vaglio.corpus import Chunk, Lang
from vaglio.llm import LLMError, build_embedder, build_generator
from vaglio.retrieval import BM25Retriever, DenseRetriever, HybridRetriever, Retriever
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


if __name__ == "__main__":
    app()
