"""Streamlit smoke tests.

These run the real app with AppTest, so they exercise the same session setup,
sidebar, workbench callbacks and approval flow that a visitor uses.
"""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"
MOCK_LABEL = "Mock (deterministic, free)"
OPENAI_LABEL = "OpenAI-compatible API"


def app() -> AppTest:
    instance = AppTest.from_file(str(APP), default_timeout=30)
    instance.run()
    return instance


def test_app_renders_with_the_mock_provider() -> None:
    at = app()

    assert not at.exception
    service = at.session_state["service"]
    assert service.provider.name == "mock"
    assert service.settings.llm_provider == "mock"
    assert any("Intake to Resolution" in title.value for title in at.title)


def test_real_model_without_a_key_falls_back_to_mock() -> None:
    at = app()

    at.radio(key="model_source").set_value(OPENAI_LABEL).run()

    assert not at.exception
    assert at.session_state["service"].provider.name == "mock"


def test_submit_and_approve_a_vpn_request() -> None:
    at = app()

    at.text_input(key="intake_email").set_value("leo@northstar.example")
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
