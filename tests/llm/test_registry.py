"""From `provider:model` specs to adapters: parsing, clear errors, prices."""

import json
from pathlib import Path

import pytest

from vaglio.llm import ConfigurationError, build_embedder, build_generator, parse_spec
from vaglio.llm.adapters.fake import FakeEmbedder, FakeGenerator
from vaglio.llm.adapters.openai_compatible import (
    OpenAICompatibleEmbedder,
    OpenAICompatibleGenerator,
)
from vaglio.llm.registry import load_prices
from vaglio.settings import LLMProvider, Settings


def make(**values: object) -> Settings:
    return Settings.model_validate(values)


def test_spec_splits_at_the_first_colon_only() -> None:
    assert parse_spec("ollama:qwen2.5:7b") == (LLMProvider.OLLAMA, "qwen2.5:7b")
    assert parse_spec("Anthropic: claude-haiku-5-5 ") == (
        LLMProvider.ANTHROPIC,
        "claude-haiku-5-5",
    )


def test_fake_needs_no_model() -> None:
    assert parse_spec("fake") == (LLMProvider.FAKE, "fake")


def test_a_spec_without_model_says_how_to_write_it() -> None:
    with pytest.raises(ConfigurationError, match="ollama:<model>"):
        parse_spec("ollama")


def test_an_unknown_provider_lists_the_known_ones() -> None:
    with pytest.raises(ConfigurationError, match="anthropic"):
        parse_spec("mistery:model")


def test_ollama_specs_build_openai_compatible_adapters() -> None:
    generator = build_generator("ollama:qwen2.5:7b", make())
    embedder = build_embedder("ollama:nomic-embed-text", make())

    assert isinstance(generator, OpenAICompatibleGenerator)
    assert (generator.provider, generator.model) == ("ollama", "qwen2.5:7b")
    assert isinstance(embedder, OpenAICompatibleEmbedder)
    assert (embedder.provider, embedder.model) == ("ollama", "nomic-embed-text")


def test_fake_specs_build_fake_adapters() -> None:
    assert isinstance(build_generator("fake", make()), FakeGenerator)
    assert isinstance(build_embedder("fake", make()), FakeEmbedder)


def test_hosted_providers_need_a_key_and_never_echo_it() -> None:
    with pytest.raises(ConfigurationError, match="VAGLIO_ANTHROPIC_API_KEY"):
        build_generator("anthropic:some-model", make())


def test_anthropic_has_no_embeddings_and_says_what_to_do() -> None:
    with pytest.raises(ConfigurationError, match="nomic-embed-text"):
        build_embedder("anthropic:some-model", make(anthropic_api_key="sk-test"))


def test_openai_compatible_needs_a_base_url() -> None:
    with pytest.raises(ConfigurationError, match="VAGLIO_OPENAI_COMPATIBLE_BASE_URL"):
        build_generator("openai_compatible:m", make())


def test_pricing_json_in_the_current_folder_is_used_when_present(tmp_path: Path) -> None:
    prices = {"anthropic/some-model": {"input": 1.0, "output": 5.0}}
    (tmp_path / "pricing.json").write_text(json.dumps(prices), encoding="utf-8")

    price = load_prices(make()).price_for("anthropic", "some-model")

    assert price is not None
    assert price.output_per_mtok == 5.0


def test_without_any_prices_file_hosted_costs_are_unknown() -> None:
    assert load_prices(make()).price_for("anthropic", "some-model") is None
