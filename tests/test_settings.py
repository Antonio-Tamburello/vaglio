"""Unit tests for runtime settings."""

from pathlib import Path

import pytest

from vaglio import __version__
from vaglio.settings import LLMProvider, api_key_for, get_settings


def test_version_is_exposed() -> None:
    assert __version__


def test_defaults_work_without_any_configuration() -> None:
    settings = get_settings()

    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.anthropic_api_key is None
    assert settings.prices_file is None
    assert settings.data_dir == Path("data")


def test_environment_variables_override_defaults(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VAGLIO_OLLAMA_BASE_URL", "http://gpu-box:11434")
    monkeypatch.setenv("VAGLIO_DATA_DIR", str(tmp_path / "elsewhere"))

    settings = get_settings()

    assert settings.ollama_base_url == "http://gpu-box:11434"
    assert settings.data_dir == tmp_path / "elsewhere"


def test_a_local_env_file_is_read(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("VAGLIO_MAX_RETRIES=7\n", encoding="utf-8")

    assert get_settings().max_retries == 7


def test_api_keys_are_never_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VAGLIO_ANTHROPIC_API_KEY", "sk-test-not-a-real-key")

    settings = get_settings()

    assert "sk-test-not-a-real-key" not in repr(settings)
    assert settings.anthropic_api_key is not None
    assert settings.anthropic_api_key.get_secret_value() == "sk-test-not-a-real-key"


def test_empty_values_count_as_not_set(monkeypatch: pytest.MonkeyPatch) -> None:
    # .env.example ships empty keys; copying it must not look like a configured key.
    monkeypatch.setenv("VAGLIO_ANTHROPIC_API_KEY", "")

    assert get_settings().anthropic_api_key is None


@pytest.mark.parametrize(
    ("name", "value"), [("VAGLIO_REQUEST_TIMEOUT_S", "0"), ("VAGLIO_MAX_RETRIES", "-1")]
)
def test_nonsense_timeouts_and_retries_are_rejected(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError, match=name.removeprefix("VAGLIO_").lower()):
        get_settings()


def test_api_key_lookup_only_for_providers_that_need_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VAGLIO_GEMINI_API_KEY", "g-test")
    settings = get_settings()

    gemini_key = api_key_for(settings, LLMProvider.GEMINI)
    assert gemini_key is not None
    assert gemini_key.get_secret_value() == "g-test"
    assert api_key_for(settings, LLMProvider.OLLAMA) is None
    assert api_key_for(settings, LLMProvider.OPENAI) is None
