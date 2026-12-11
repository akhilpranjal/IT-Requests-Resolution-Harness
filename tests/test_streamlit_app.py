"""Streamlit smoke tests.

These run the real app with AppTest, so they exercise the same session setup,
sidebar, workbench callbacks and approval flow that a visitor uses.
"""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"

_ENV_VARS = (
    "OPENAI_API_KEY",
    "LLM_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "LLM_PROVIDER",
    "LLM_MODEL",
    "LLM_BASE_URL",
    "GEMINI_MODEL",
    "SHARED_KEY_SESSION_LIMIT",
    "SHARED_KEY_MAX_CHARS",
)


def app() -> AppTest:
    instance = AppTest.from_file(str(APP), default_timeout=30)
    instance.run()
    return instance


def clear_model_env(monkeypatch) -> None:
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_app_renders_with_the_deterministic_engine(monkeypatch) -> None:
    clear_model_env(monkeypatch)
    at = app()

    assert not at.exception
    service = at.session_state["service"]
    assert service.provider.name == "mock"
    assert service.settings.llm_provider == "mock"
    assert any("IT Service Desk" in markdown.value for markdown in at.markdown)
    assert len(at.radio) == 0


def test_configured_gemini_key_is_used_automatically(monkeypatch) -> None:
    clear_model_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-key")

    at = app()

    assert not at.exception
    settings = at.session_state["service"].settings
    assert settings.llm_provider == "openai"
    assert settings.llm_api_key == "AIza-test-key"
    assert settings.llm_base_url.startswith("https://generativelanguage.googleapis.com")
    assert settings.llm_model == "gemini-2.5-flash"
    assert settings.llm_json_mode is False
    assert len(at.radio) == 0
    assert any("Gemini" in caption.value for caption in at.sidebar.caption)


def test_submit_and_approve_a_vpn_request(monkeypatch) -> None:
    clear_model_env(monkeypatch)
    at = app()

    at.text_input(key="intake_email").set_value("leo@example.com")
    at.text_area(key="intake_text").set_value(
        "My VPN keeps dropping and I can't connect. This is blocking my work."
    )
    at.button(key="submit_request").click().run()

    assert not at.exception
    current = at.session_state["current"]
    assert current["status"] == "pending_approval"
    assert current["interrupt"]["required_role"] == "reviewer"

    at.selectbox(key="acting_role").set_value("reviewer").run()
    at.button(key="submit_decision").click().run()

    assert not at.exception
    current = at.session_state["current"]
    assert current["status"] == "resolved"
    assert current["state"]["resolution"]["action"] == "reset_vpn"

    service = at.session_state["service"]
    verification = service.verify_audit()
    assert verification["valid"] is True
    assert verification["events"] > 0
