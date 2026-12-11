# CLAUDE.md

Instructions for Claude Code in this repository. Humans: see [CONTRIBUTING.md](CONTRIBUTING.md).

## What Vaglio is

A measurement of LLM judges. A small RAG over EU law (the GDPR, English and Italian) produces
answers; a person labels them; several judges label the same answers; Vaglio reports how far each
judge agrees with the person. The RAG is a test bench, the measurement is the product.

## Layout

- `src/vaglio/` — the package. `cli.py` is thin (parsing and printing); logic lives in the
  modules: `corpus.py` (download, parse, chunk), `retrieval.py` (BM25, dense, hybrid),
  `answer.py` (prompt, citations, refusals), `questions.py` (golden questions), `runs.py`
  (frozen answers), `labels.py` (human labels), `judges.py` (LLM judges), `report.py` (metrics),
  `visual.py` (HTML/SVG report), `llm/` (providers behind two ports).
- `prompts/` — versioned prompt files. Never edit a released version: add `-v2`.
- `corpus/` — the committed chunks (public EU law). `data/` — downloads and caches, not in git.
- `tests/` — offline tests; `tests/fixtures/` holds an invented regulation in the EUR-Lex layout.
- `docs/` — the owner's personal study notes, in Italian, ignored by git. Do not put project
  documentation there; README, LABELING.md, `reports/` and docstrings are the public docs.

## Rules

1. **Tests come with every change.** New or changed behaviour gets tests, written before or with
   the code. The Stop hook checks this.
2. **Never commit, push, reset or clean.** The human reviews and commits.
3. **Never read or write `.env` files**, and never put real secrets, personal data or company
   names in code, tests, fixtures or docs.
4. **Never create `.claude/.quick` yourself.** Only the human decides a change is trivial.
5. **English** for code, comments and repository docs (`docs/` is the exception, see above).
6. **Interfaces first**: providers, retrievers and judges are adapters behind a small interface,
   selected by name. Models are always passed as `provider:model`.
7. **Measurement hygiene**: human labels are the reference; the test split is never used to
   calibrate; paid runs respect the spend cap. Ask the `eval-reviewer` agent when in doubt.
8. **Before saying a task is done**: `uv run ruff check .`, `uv run pyright` and
   `uv run pytest -q` pass; README and CHANGELOG are updated when users would notice.
9. **Ask before adding a dependency** and explain why it is worth it.

## Commands

- `uv run pytest -q` — offline tests (`-m live` for the few that call real models)
- `uv run ruff check . && uv run ruff format --check .` — lint and format
- `uv run pyright` — strict types
- `uv run vaglio --help` — the CLI
