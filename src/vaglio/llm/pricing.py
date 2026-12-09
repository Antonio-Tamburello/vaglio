"""What a model call costs.

Vaglio ships no prices for hosted models: they change often and a stale number
in a results table is worse than no number. Local models (Ollama) cost nothing
per call. For hosted models you provide your current prices in a JSON file
(`VAGLIO_PRICES_FILE`); anything not listed is reported as unknown.

File format, prices in USD per million tokens:

    {"anthropic/model-name": {"input": 3.0, "output": 15.0}}
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from vaglio.llm.types import ConfigurationError, Usage

# Providers that run on your own machine: no per-call price.
FREE_PROVIDERS = frozenset({"ollama", "fake"})


@dataclass(frozen=True, slots=True)
class Price:
    """USD per million tokens."""

    input_per_mtok: float
    output_per_mtok: float


FREE = Price(input_per_mtok=0.0, output_per_mtok=0.0)


class PriceTable:
    """Prices by `provider/model`, loaded once."""

    def __init__(self, prices: dict[str, Price] | None = None) -> None:
        self._prices = dict(prices or {})

    @classmethod
    def from_file(cls, path: Path | None) -> PriceTable:
        """Load prices from a JSON file (format in the module docstring). None: no prices.

        Every problem is a `ConfigurationError` whose message names the file and, when it
        is about one entry, the entry's key, so the user knows exactly what to fix:
        - the file does not exist or is not valid JSON;
        - the top level is not an object;
        - an entry is not an object with numeric "input" and "output";
        - a price is negative.
        """
        if path is None:
            return cls()
        try:
            raw: object = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ConfigurationError(f"prices file {path}: cannot read it ({error})") from error
        if not isinstance(raw, dict):
            raise ConfigurationError(f"prices file {path}: expected an object of models")
        prices: dict[str, Price] = {}
        for key, entry in cast(dict[str, object], raw).items():
            prices[key] = _parse_price(path, key, entry)
        return cls(prices)

    def price_for(self, provider: str, model: str) -> Price | None:
        if provider in FREE_PROVIDERS:
            return FREE
        return self._prices.get(f"{provider}/{model}")


def _parse_price(path: Path, key: str, entry: object) -> Price:
    def fail(reason: str) -> ConfigurationError:
        return ConfigurationError(f'prices file {path}: entry "{key}" {reason}')

    if not isinstance(entry, dict):
        raise fail('must be an object like {"input": 1.0, "output": 2.0}')
    fields = cast(dict[str, object], entry)
    values: list[float] = []
    for name in ("input", "output"):
        value = fields.get(name)
        # bool is a subclass of int in Python: `true` is not a price.
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise fail(f'needs a number for "{name}"')
        if value < 0:
            raise fail(f'has a negative "{name}" price')
        values.append(float(value))
    return Price(input_per_mtok=values[0], output_per_mtok=values[1])


def estimate_cost(usage: Usage, price: Price | None) -> float | None:
    """Cost in USD of one call, rounded to 6 decimals, or None when it cannot be known.

    Rules:
    - no price for the model → None (unknown, never 0);
    - the provider did not report input or output tokens → None;
    - otherwise: input_tokens * input price + output_tokens * output price,
      where prices are per million tokens.

    Example: 1,000 input and 500 output tokens at 3.0 / 15.0 USD per million
    → 0.003 + 0.0075 = 0.0105.
    """
    if price is None or usage.input_tokens is None or usage.output_tokens is None:
        return None
    cost = (
        usage.input_tokens * price.input_per_mtok + usage.output_tokens * price.output_per_mtok
    ) / 1_000_000
    return round(cost, 6)
