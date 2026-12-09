"""Runtime configuration, read from environment variables.

Why environment variables: the same code runs locally and in CI without changes, and
secrets never live in the repository. A local `.env` file is supported for convenience;
`.env.example` documents every variable without real values.

Which model to use is NOT a setting: every command takes it as `provider:model`
(`-m anthropic:claude-haiku-5-5`), because one experiment uses several models at once.
Settings hold only what is the same for every model of a provider: keys and addresses.

Every variable is prefixed with `VAGLIO_` so it cannot clash with other tools.
"""

from enum import StrEnum
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMProvider(StrEnum):
    """Model providers Vaglio can talk to. Each one has an adapter in `vaglio.llm.adapters`."""

    OLLAMA = "ollama"
    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    GEMINI = "gemini"
    OPENAI_COMPATIBLE = "openai_compatible"
    FAKE = "fake"  # deterministic provider for tests and demos, no network


class Settings(BaseSettings):
    """All settings in one validated object. With no `.env` at all, local Ollama is used."""

    model_config = SettingsConfigDict(
        env_prefix="VAGLIO_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        # `VAGLIO_ANTHROPIC_API_KEY=` (empty, as in .env.example) means "not set".
        env_ignore_empty=True,
    )

    ollama_base_url: str = "http://localhost:11434"
    openai_compatible_base_url: str | None = None  # vLLM, LM Studio, a proxy...

    # SecretStr keeps keys out of logs and reprs: printing settings shows "**********".
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    openai_compatible_api_key: SecretStr | None = None

    # Every model call: how long to wait, and how many times to retry temporary errors.
    request_timeout_s: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=3, ge=0)
    # JSON file with your prices per million tokens. None: `pricing.json` in the current
    # folder if it exists; otherwise hosted-model costs are reported as unknown, never
    # guessed. Format in `vaglio.llm.pricing`.
    prices_file: Path | None = None

    # Where downloads, indexes and run outputs go. Ignored by git.
    data_dir: Path = Path("data")


# The setting that holds the API key of each provider that needs one.
API_KEY_SETTING: dict[LLMProvider, str] = {
    LLMProvider.ANTHROPIC: "anthropic_api_key",
    LLMProvider.OPENAI: "openai_api_key",
    LLMProvider.GEMINI: "gemini_api_key",
}


def api_key_for(settings: Settings, provider: LLMProvider) -> SecretStr | None:
    """The API key configured for `provider`, or None (also when it needs none)."""
    field_name = API_KEY_SETTING.get(provider)
    if field_name is None:
        return None
    key: SecretStr | None = getattr(settings, field_name)
    return key


def get_settings() -> Settings:
    """Build settings from the current environment.

    A function rather than a module-level global, so tests can change the
    environment and get a fresh object.
    """
    return Settings()
