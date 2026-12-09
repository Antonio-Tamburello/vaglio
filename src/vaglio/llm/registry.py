"""From a `provider:model` spec to a ready `Generator` or `Embedder`.

One experiment uses several models at once (one writes the answers, another judges
them), so the model is never a global setting: every command receives a spec such as
`anthropic:claude-haiku-5-5` or `ollama:qwen2.5:7b`. Settings only provide keys and
addresses.

Each provider registers one factory per capability. Adding a provider means writing
an adapter and registering it here; nothing else in Vaglio changes.

Hosted SDKs are imported inside their factory, so someone who only uses Ollama never
needs them installed, and a missing extra produces a clear message.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import NoReturn

from vaglio.llm.adapters.fake import FakeEmbedder, FakeGenerator
from vaglio.llm.adapters.openai_compatible import (
    OpenAICompatibleEmbedder,
    OpenAICompatibleGenerator,
)
from vaglio.llm.ports import Embedder, Generator
from vaglio.llm.pricing import PriceTable
from vaglio.llm.types import ConfigurationError
from vaglio.settings import LLMProvider, Settings, api_key_for

DEFAULT_PRICES_FILE = Path("pricing.json")

GeneratorFactory = Callable[[Settings, str, PriceTable], Generator]
EmbedderFactory = Callable[[Settings, str, PriceTable], Embedder]


def parse_spec(spec: str) -> tuple[LLMProvider, str]:
    """Split `provider:model` at the FIRST colon: Ollama tags contain colons too.

    `ollama:qwen2.5:7b` -> (OLLAMA, "qwen2.5:7b"). `fake` alone is allowed (no model needed).
    """
    name, _, model = spec.partition(":")
    try:
        provider = LLMProvider(name.strip().lower())
    except ValueError:
        known = ", ".join(p.value for p in LLMProvider)
        raise ConfigurationError(
            f'unknown provider "{name}" in "{spec}". Use provider:model, provider one of: {known}'
        ) from None
    model = model.strip()
    if not model:
        if provider is LLMProvider.FAKE:
            return provider, "fake"
        raise ConfigurationError(f'"{spec}" has no model: write it as {provider.value}:<model>')
    return provider, model


def load_prices(settings: Settings) -> PriceTable:
    """The configured prices file, or `pricing.json` here if present, or no prices."""
    if settings.prices_file is not None:
        return PriceTable.from_file(settings.prices_file)
    if DEFAULT_PRICES_FILE.exists():
        return PriceTable.from_file(DEFAULT_PRICES_FILE)
    return PriceTable()


def _key(settings: Settings, provider: LLMProvider) -> str:
    key = api_key_for(settings, provider)
    if key is None:
        raise ConfigurationError(
            f"{provider.value} needs an API key: set VAGLIO_{provider.value.upper()}_API_KEY."
        )
    return key.get_secret_value()


def _missing_extra(provider: str, error: ImportError) -> NoReturn:
    raise ConfigurationError(
        f"{provider} support is not installed: run `uv sync --extra {provider}`."
    ) from error


def _openai_like(settings: Settings, provider: LLMProvider) -> dict[str, str | None]:
    if provider is LLMProvider.OLLAMA:
        return {"base_url": settings.ollama_base_url.rstrip("/") + "/v1", "api_key": None}
    if provider is LLMProvider.OPENAI:
        return {"base_url": None, "api_key": _key(settings, provider)}
    if not settings.openai_compatible_base_url:
        raise ConfigurationError("openai_compatible needs VAGLIO_OPENAI_COMPATIBLE_BASE_URL.")
    key = settings.openai_compatible_api_key
    return {
        "base_url": settings.openai_compatible_base_url,
        "api_key": key.get_secret_value() if key else None,
    }


def _common(settings: Settings, prices: PriceTable) -> dict[str, object]:
    return {
        "timeout_s": settings.request_timeout_s,
        "retries": settings.max_retries,
        "price_for": prices.price_for,
    }


def _openai_like_generator(provider: LLMProvider) -> GeneratorFactory:
    def build(settings: Settings, model: str, prices: PriceTable) -> Generator:
        return OpenAICompatibleGenerator(
            provider=provider.value,
            model=model,
            **_openai_like(settings, provider),  # pyright: ignore[reportArgumentType]
            **_common(settings, prices),  # pyright: ignore[reportArgumentType]
        )

    return build


def _openai_like_embedder(provider: LLMProvider) -> EmbedderFactory:
    def build(settings: Settings, model: str, prices: PriceTable) -> Embedder:
        return OpenAICompatibleEmbedder(
            provider=provider.value,
            model=model,
            **_openai_like(settings, provider),  # pyright: ignore[reportArgumentType]
            **_common(settings, prices),  # pyright: ignore[reportArgumentType]
        )

    return build


def _anthropic_generator(settings: Settings, model: str, prices: PriceTable) -> Generator:
    try:
        from vaglio.llm.adapters.anthropic import AnthropicGenerator
    except ImportError as error:
        _missing_extra("anthropic", error)
    return AnthropicGenerator(
        model=model,
        api_key=_key(settings, LLMProvider.ANTHROPIC),
        **_common(settings, prices),  # pyright: ignore[reportArgumentType]
    )


def _gemini_generator(settings: Settings, model: str, prices: PriceTable) -> Generator:
    try:
        from vaglio.llm.adapters.gemini import GeminiGenerator
    except ImportError as error:
        _missing_extra("gemini", error)
    return GeminiGenerator(
        model=model,
        api_key=_key(settings, LLMProvider.GEMINI),
        **_common(settings, prices),  # pyright: ignore[reportArgumentType]
    )


def _gemini_embedder(settings: Settings, model: str, prices: PriceTable) -> Embedder:
    try:
        from vaglio.llm.adapters.gemini import GeminiEmbedder
    except ImportError as error:
        _missing_extra("gemini", error)
    return GeminiEmbedder(
        model=model,
        api_key=_key(settings, LLMProvider.GEMINI),
        **_common(settings, prices),  # pyright: ignore[reportArgumentType]
    )


GENERATORS: dict[LLMProvider, GeneratorFactory] = {
    LLMProvider.FAKE: lambda _settings, model, _prices: FakeGenerator(model),
    LLMProvider.OLLAMA: _openai_like_generator(LLMProvider.OLLAMA),
    LLMProvider.OPENAI: _openai_like_generator(LLMProvider.OPENAI),
    LLMProvider.OPENAI_COMPATIBLE: _openai_like_generator(LLMProvider.OPENAI_COMPATIBLE),
    LLMProvider.ANTHROPIC: _anthropic_generator,
    LLMProvider.GEMINI: _gemini_generator,
}

EMBEDDERS: dict[LLMProvider, EmbedderFactory] = {
    LLMProvider.FAKE: lambda _settings, model, _prices: FakeEmbedder(model),
    LLMProvider.OLLAMA: _openai_like_embedder(LLMProvider.OLLAMA),
    LLMProvider.OPENAI: _openai_like_embedder(LLMProvider.OPENAI),
    LLMProvider.OPENAI_COMPATIBLE: _openai_like_embedder(LLMProvider.OPENAI_COMPATIBLE),
    LLMProvider.GEMINI: _gemini_embedder,
    # No Anthropic entry: it has no embedding API.
}


def build_generator(spec: str, settings: Settings, prices: PriceTable | None = None) -> Generator:
    """A generator for `provider:model`, e.g. `anthropic:claude-haiku-5-5`."""
    provider, model = parse_spec(spec)
    return GENERATORS[provider](settings, model, prices or load_prices(settings))


def build_embedder(spec: str, settings: Settings, prices: PriceTable | None = None) -> Embedder:
    """An embedder for `provider:model`, e.g. `ollama:nomic-embed-text`."""
    provider, model = parse_spec(spec)
    factory = EMBEDDERS.get(provider)
    if factory is None:
        raise ConfigurationError(
            f"{provider.value} has no embedding API: use another provider for embeddings, "
            "for example ollama:nomic-embed-text."
        )
    return factory(settings, model, prices or load_prices(settings))
