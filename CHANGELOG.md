# Changelog

## Unreleased

### Added

- `vaglio ingest`: downloads the GDPR (English and Italian) from the EU Publications Office and
  splits it into citable chunks: one per numbered paragraph, at most ~220 words.
- `vaglio search`: BM25, dense (embeddings, cached on disk) or hybrid (Reciprocal Rank Fusion).
- `vaglio ask`: an answer with citations to the excerpts, or an explicit refusal when the
  documents do not contain it; tokens, latency and cost of every call.
- `questions/questions.jsonl`: 40 golden questions (single, multi, refuse) with expected
  answers in English and Italian and their gold sources, split 20 dev / 20 test.
  `vaglio questions` validates the file and checks every gold source exists in the corpus.
- `runs/<name>/`: answers frozen on disk (`run.json` + `answers.jsonl`, excerpts as chunk ids).
  `vaglio import-answers` freezes answers copied from `vaglio ask --show-excerpts` output; it
  runs the retriever again and stops if the excerpts differ from the transcript.
- `vaglio label`: label a run's answers by hand (question, expected answer, excerpts with the
  gold ones marked, answer), saved to `runs/<run>/labels-human.jsonl` after every answer.
  `LABELING.md` holds the criteria.
- Providers behind one interface, selected as `provider:model`: Ollama, Anthropic, OpenAI,
  Gemini, any OpenAI-compatible server, and a deterministic fake for tests.

### Changed

- Restarted from a single Python package. The v0 monorepo (web app, API, Postgres) was dropped:
  the project now measures LLM judges and needs only a CLI.
