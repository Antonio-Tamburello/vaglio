"""Cost estimates: unknown is never reported as zero."""

import json
from pathlib import Path

import pytest

from vaglio.llm.pricing import FREE, Price, PriceTable, estimate_cost
from vaglio.llm.types import ConfigurationError, Usage

PRICE = Price(input_per_mtok=3.0, output_per_mtok=15.0)


def test_cost_is_tokens_times_price_per_million() -> None:
    usage = Usage(input_tokens=1_000, output_tokens=500)

    assert estimate_cost(usage, PRICE) == pytest.approx(0.0105)


def test_cost_without_a_price_is_unknown() -> None:
    assert estimate_cost(Usage(input_tokens=10, output_tokens=10), None) is None


@pytest.mark.parametrize(
    "usage",
    [Usage(input_tokens=None, output_tokens=5), Usage(input_tokens=5, output_tokens=None), Usage()],
)
def test_cost_with_missing_token_counts_is_unknown(usage: Usage) -> None:
    assert estimate_cost(usage, PRICE) is None


def test_free_models_cost_zero_not_unknown() -> None:
    assert estimate_cost(Usage(input_tokens=1_000, output_tokens=1_000), FREE) == 0.0


def test_zero_tokens_cost_zero() -> None:
    assert estimate_cost(Usage(input_tokens=0, output_tokens=0), PRICE) == 0.0


def test_cost_is_rounded_to_six_decimals() -> None:
    # 1 input token at 3.0 USD per million = 0.000003; 1 output token = 0.000015.
    cost = estimate_cost(Usage(input_tokens=1, output_tokens=1), PRICE)

    assert cost == 0.000018
    # A price that would need more decimals is rounded, not kept with float noise.
    assert estimate_cost(Usage(input_tokens=1, output_tokens=0), Price(0.1234567, 0)) == 0.0
    assert estimate_cost(Usage(input_tokens=10, output_tokens=0), Price(0.1234567, 0)) == 0.000001


def test_local_providers_are_free_without_any_price_file() -> None:
    table = PriceTable()

    assert table.price_for("ollama", "llama3.2") == FREE
    assert table.price_for("fake", "anything") == FREE


def test_hosted_models_have_no_price_unless_configured(tmp_path: Path) -> None:
    prices = tmp_path / "prices.json"
    prices.write_text(json.dumps({"anthropic/some-model": {"input": 3.0, "output": 15.0}}))

    table = PriceTable.from_file(prices)

    assert table.price_for("anthropic", "some-model") == PRICE
    assert table.price_for("anthropic", "other-model") is None
    assert PriceTable.from_file(None).price_for("openai", "any") is None


# --------------------------------------------------- loading the price file ----


def write(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "prices.json"
    path.write_text(content)
    return path


def test_integer_prices_are_accepted_as_floats(tmp_path: Path) -> None:
    path = write(tmp_path, '{"openai/m": {"input": 1, "output": 2}}')

    assert PriceTable.from_file(path).price_for("openai", "m") == Price(1.0, 2.0)


def test_an_empty_object_means_no_prices(tmp_path: Path) -> None:
    assert PriceTable.from_file(write(tmp_path, "{}")).price_for("openai", "m") is None


def test_a_missing_file_is_a_configuration_error_naming_it(tmp_path: Path) -> None:
    missing = tmp_path / "nope.json"

    with pytest.raises(ConfigurationError, match=r"nope\.json"):
        PriceTable.from_file(missing)


def test_invalid_json_is_a_configuration_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match=r"prices\.json"):
        PriceTable.from_file(write(tmp_path, "{not json"))


def test_the_top_level_must_be_an_object(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="object"):
        PriceTable.from_file(write(tmp_path, "[1, 2]"))


@pytest.mark.parametrize(
    ("entry", "problem"),
    [
        ('"cheap"', "object"),
        ('{"input": 1.0}', "output"),
        ('{"output": 1.0}', "input"),
        ('{"input": "1.0", "output": 2.0}', "input"),
        ('{"input": true, "output": 2.0}', "input"),
        ('{"input": 1.0, "output": -2.0}', "negative"),
    ],
)
def test_bad_entries_name_the_model_and_the_problem(
    tmp_path: Path, entry: str, problem: str
) -> None:
    path = write(tmp_path, f'{{"anthropic/some-model": {entry}}}')

    with pytest.raises(ConfigurationError, match=problem) as raised:
        PriceTable.from_file(path)
    assert "anthropic/some-model" in str(raised.value)
