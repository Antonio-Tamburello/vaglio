# Changelog

## 0.1.0 — 2026-12-11

First release: 40 golden questions over the GDPR, frozen RAG answers, human labels and 15 LLM
judges (5 models × 3 prompts) measured against them.

### Added

- `vaglio ingest`: downloads the GDPR (English and Italian) from the EU Publications Office and
  splits it into citable chunks, one per numbered paragraph.
- `vaglio search` and `vaglio ask`: BM25, dense or hybrid retrieval, and answers with citations
  to the excerpts or an explicit refusal; tokens, latency and cost of every call.
- `questions/questions.jsonl`: 40 golden questions (single, multi, refuse) in English and
  Italian, with expected answers and gold sources, split 20 dev / 20 test. `vaglio questions`
  validates the file.
- Frozen runs in `runs/<name>/`: `vaglio generate` answers every question,
  `vaglio import-answers` freezes answers copied from the terminal. A run is never overwritten.
- Human labels: `vaglio label` (correct, supported, refusal_ok, note), criteria in
  `LABELING.md`. `labels-human-reviewed.jsonl` holds the labels corrected after reviewing the
  judges' disagreements; the original file never changes.
- LLM judges: `vaglio judge`, one model plus one prompt file. Three prompts: `naive-v1`,
  `calibrated-v1` (the labeling criteria) and `calibrated-v2` (+ the reference answer).
  Unreadable replies are recorded as errors and retried, never guessed.
- `vaglio report`: every judge against the human labels, by split: bad answers caught, false
  alarms, agreement and Cohen's kappa per label, time and cost relative to the most expensive
  judge (computed from tokens and your local `pricing.json`). Best judge highlighted.
  `--markdown` for the README, `--html` for `reports/` (page, SVG chart, JSON).
- Providers behind one interface, selected as `provider:model`: Ollama, Anthropic, OpenAI,
  Gemini, any OpenAI-compatible server, and a deterministic fake for tests.

### Changed

- Restarted from a single Python package. The v0 monorepo (web app, API, Postgres) was dropped:
  the project now measures LLM judges and needs only a CLI.
