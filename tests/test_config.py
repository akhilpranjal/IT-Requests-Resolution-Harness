"""Settings validation: bad configuration should fail fast at startup."""

from __future__ import annotations

import os

import pytest

from intake_resolution.config import Settings, normalize_gemini_base_url


@pytest.mark.parametrize(
    "overrides",
    [
        {"confidence_threshold": -0.01},
        {"confidence_threshold": 1.01},
        {"request_max_chars": 0},
        {"max_llm_retries": -1},
        {"llm_timeout_s": 0},
        {"pricing_input_per_mtok": -1},
        {"pricing_output_per_mtok": -1},
    ],
)
def test_invalid_settings_are_rejected(overrides: dict) -> None:
    with pytest.raises(ValueError):
        Settings(**overrides)


def test_default_settings_are_valid() -> None:
    settings = Settings()

    assert settings.confidence_threshold == 0.75
    assert settings.request_max_chars == 4000
    assert settings.llm_timeout_s > 0


def test_from_env_reads_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONFIDENCE_THRESHOLD", "0.5")
    monkeypatch.setenv("REQUEST_MAX_CHARS", "1234")
    monkeypatch.setenv("MAX_LLM_RETRIES", "0")

    settings = Settings.from_env()

    assert settings.confidence_threshold == 0.5
    assert settings.request_max_chars == 1234
    assert settings.max_llm_retries == 0


def test_from_env_hides_langsmith_payloads_when_tracing_is_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.delenv("LANGSMITH_HIDE_INPUTS", raising=False)
    monkeypatch.delenv("LANGSMITH_HIDE_OUTPUTS", raising=False)

    Settings.from_env()

    assert os.environ["LANGSMITH_HIDE_INPUTS"] == "true"
    assert os.environ["LANGSMITH_HIDE_OUTPUTS"] == "true"


def test_from_env_defaults_to_the_gemini_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "google")
    monkeypatch.setenv("LLM_MODEL", "gemini-2.5-flash")
    monkeypatch.delenv("LLM_BASE_URL", raising=False)

    settings = Settings.from_env()

    assert settings.llm_provider == "google"
    assert settings.llm_model == "gemini-2.5-flash"
    assert settings.llm_base_url == "https://generativelanguage.googleapis.com/v1beta/openai"


@pytest.mark.parametrize(
    "base_url",
    [
        "https://googleapis.com",
        "https://googleapis.com/chat/completions",
        "https://generativelanguage.googleapis.com",
    ],
)
def test_gemini_base_url_normalizes_common_misconfigurations(base_url: str) -> None:
    assert normalize_gemini_base_url(base_url) == (
        "https://generativelanguage.googleapis.com/v1beta/openai"
    )


def test_from_env_normalizes_googleapis_host_only_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "google")
    monkeypatch.setenv("LLM_BASE_URL", "https://googleapis.com")

    settings = Settings.from_env()

    assert settings.llm_base_url == "https://generativelanguage.googleapis.com/v1beta/openai"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("LLM_TIMEOUT_S", "not-a-number"),
        ("MAX_LLM_RETRIES", "three"),
        ("PORT", "eight-thousand"),
        ("LLM_JSON_MODE", "sometimes"),
    ],
)
def test_invalid_env_values_fail_with_a_clear_error(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    value: str,
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError, match=name):
        Settings.from_env()
