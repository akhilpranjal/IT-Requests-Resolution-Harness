"""Settings validation: bad configuration should fail fast at startup."""

from __future__ import annotations

import pytest

from intake_resolution.config import Settings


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
