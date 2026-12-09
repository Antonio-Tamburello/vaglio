# Vaglio

**How far can you trust your LLM judge?**

LLM judges grade the answers of RAG systems everywhere, usually without anyone checking how
often they are wrong. Vaglio measures it: a small RAG over EU law produces answers, a person
labels them, and three judges label the same answers. Each judge is compared with the person,
on answers never used to tune it.

> _Vaglio_ is Italian for "sieve": to pass something through the _vaglio_ means to examine it
> carefully and keep only what holds up.

> **Status: in progress.** The corpus, retrieval and answering work. Answer generation, human
> labelling, judges and the agreement report are next. Results will appear here.

## The experiment

| Who labels | What it is |
| --- | --- |
| **A person** | Labels every answer by hand: the reference |
| **ragas** | The off-the-shelf judge most teams use |
| **A naive judge** | The prompt anyone would write first |
| **A calibrated judge** | Explicit criteria, examples from the human labels, blind to the label |

The documents are the GDPR in **English and Italian**: every official language version is
equally authentic, so the same questions can be asked in both, and the judges compared across
languages.

## Try it

Requirements: [uv](https://docs.astral.sh/uv/). Optional: [Ollama](https://ollama.com) for local
models, or an API key (see `.env.example`).

```sh
uv sync
uv run vaglio ingest                                   # download and chunk the GDPR (en, it)
uv run vaglio search "right to erasure" -r bm25        # what the retriever finds, no model
uv run vaglio ask "Can I ask a company to delete my data?" -m ollama:qwen2.5:7b
uv run vaglio ask "Posso chiedere di cancellare i miei dati?" -l it -m anthropic:claude-haiku-5-5
```

Models are always given as `provider:model`: `ollama`, `anthropic`, `openai`, `gemini`,
`openai_compatible`, or `fake` (deterministic, no network) for tests.

## How it is built

- One Python package, a thin CLI, strict types (pyright), offline tests (pytest), CI on GitHub.
- Retrieval is deliberately small: BM25, embeddings with an on-disk cache, and a hybrid of the
  two with Reciprocal Rank Fusion. No vector database.
- Prompts are versioned files in `prompts/`; old versions stay runnable.
- Developed with Claude Code inside explicit guardrails ([CLAUDE.md](CLAUDE.md), `.claude/`):
  hooks block commits and secret files, and refuse to finish while tests are missing or red.
  Design, evaluation and review are human.

## License

Code: [Apache-2.0](LICENSE). Corpus: © European Union, reuse authorised with acknowledgement of
the source; see [corpus/README.md](corpus/README.md).
