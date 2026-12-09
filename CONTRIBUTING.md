# Contributing

Thanks for looking. Vaglio is a small research project; issues and pull requests are welcome.

1. `uv sync` installs everything, including the dev tools.
2. Before a pull request: `uv run ruff check .`, `uv run pyright` and `uv run pytest -q` pass.
3. New behaviour comes with tests. Tests are offline: use the `fake` provider and the fixture in
   `tests/fixtures/`.
4. Prompts are versioned: add `prompts/answer-v2.md` rather than editing `answer-v1.md`, so old
   results stay reproducible.
5. No personal data, ever. The corpus is public EU law.
