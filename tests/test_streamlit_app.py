"""Streamlit smoke tests.

These run the real app with AppTest, so they exercise the same session setup,
sidebar, workbench callbacks and approval flow that a visitor uses.
"""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

import streamlit_app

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
    "REVIEW_DB_PATH",
    "REVIEW_QUEUE_ENABLED",
    "REVIEWER_EMAILS",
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
    assert any("How can we help?" in markdown.value for markdown in at.markdown)
    assert at.text_input(key="intake_email").value == ""
    assert at.text_area(key="intake_text").value == ""
    assert len(at.metric) == 0
    assert len(at.dataframe) == 0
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


def test_malformed_gemini_host_is_normalized(monkeypatch) -> None:
    clear_model_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_API_KEY", "AIza-test-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://googleapis.com")
    monkeypatch.setenv("LLM_MODEL", "gemini-2.5-flash")

    at = app()

    assert not at.exception
    settings = at.session_state["service"].settings
    assert settings.llm_base_url == ("https://generativelanguage.googleapis.com/v1beta/openai")


def test_review_queue_requires_enabled_oidc_and_allowlisted_reviewer(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        streamlit_app,
        "_secret_data",
        lambda: {
            "review": {
                "enabled": True,
                "database_path": str(tmp_path / "reviews.sqlite"),
                "reviewer_emails": ["reviewer@example.com"],
            },
            "auth": {
                "redirect_uri": "https://example.com/oauth2callback",
                "cookie_secret": "local-test-secret",
                "client_id": "client-id",
                "client_secret": "client-secret",
                "server_metadata_url": "https://accounts.google.com/.well-known/openid-configuration",
            },
        },
    )

    config = streamlit_app._read_review_config()

    assert config.active is True
    assert config.database_path == tmp_path / "reviews.sqlite"
    assert config.reviewer_emails == frozenset({"reviewer@example.com"})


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
    assert any("Your request has been processed." in item.value for item in at.success)

    service = at.session_state["service"]
    verification = service.verify_audit()
    assert verification["valid"] is True
    assert verification["events"] > 0

    at.button(key="start_another_request").click().run()

    assert at.session_state["current"] is None
    assert at.text_input(key="intake_email").value == ""
    assert at.text_area(key="intake_text").value == ""


def test_ticket_details_explain_outcome_and_prototype_next_steps(monkeypatch) -> None:
    clear_model_env(monkeypatch)
    at = app()

    at.text_input(key="intake_email").set_value("leo@example.com")
    at.text_area(key="intake_text").set_value(
        "My VPN keeps dropping and I can't connect. This is blocking my work."
    )
    at.button(key="submit_request").click().run()
    at.selectbox(key="acting_role").set_value("reviewer").run()
    at.radio(key="approval_decision").set_value("edit").run()
    at.selectbox(key="approval_action").set_value("create_ticket").run()
    at.button(key="submit_decision").click().run()

    assert not at.exception
    resolution = at.session_state["current"]["state"]["resolution"]
    assert resolution["ticket_id"].startswith("TKT-")
    assert any("Ticket reference:" in item.value for item in at.markdown)
    assert any("Assigned queue:" in item.value for item in at.markdown)
    assert any("does not create a ticket in a live service desk" in item.value for item in at.info)
    assert len(at.get("expander")) >= 2
