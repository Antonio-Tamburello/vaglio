# Changelog

## Unreleased

### Added

- `vaglio ingest`: downloads the GDPR (English and Italian) from the EU Publications Office and
  splits it into citable chunks: one per numbered paragraph, at most ~220 words.
- `vaglio search`: BM25, dense (embeddings, cached on disk) or hybrid (Reciprocal Rank Fusion).
- `vaglio ask`: an answer with citations to the excerpts, or an explicit refusal when the
  documents do not contain it; tokens, latency and cost of every call.
- Providers behind one interface, selected as `provider:model`: Ollama, Anthropic, OpenAI,
  Gemini, any OpenAI-compatible server, and a deterministic fake for tests.

### Changed

- Restarted from a single Python package. The v0 monorepo (web app, API, Postgres) was dropped:
  the project now measures LLM judges and needs only a CLI.
