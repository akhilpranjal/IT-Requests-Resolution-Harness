"""Streamlit smoke tests.

These run the real app with AppTest, so they exercise the same session setup,
sidebar, workbench callbacks and approval flow that a visitor uses.
"""

from __future__ import annotations

import os
from pathlib import Path

from streamlit.testing.v1 import AppTest

import streamlit_app
from intake_resolution.review import ReviewStore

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
    "LANGSMITH_TRACING",
    "LANGSMITH_API_KEY",
    "LANGSMITH_PROJECT",
    "LANGSMITH_ENDPOINT",
    "LANGSMITH_HIDE_INPUTS",
    "LANGSMITH_HIDE_OUTPUTS",
)


def app() -> AppTest:
    instance = AppTest.from_file(str(APP), default_timeout=30)
    instance.run()
    return instance


def clear_model_env(monkeypatch) -> None:
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def render_review_queue(service, review_config, reviewer_email):
    import streamlit_app

    streamlit_app._render_review_queue(service, review_config, reviewer_email)


def render_evaluation_dashboard(service):
    import streamlit_app

    streamlit_app._render_evaluation_dashboard(service)


def render_langsmith_configuration():
    import streamlit_app

    streamlit_app._configure_langsmith()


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


def test_langsmith_tracing_is_opt_in_and_hides_request_payloads(monkeypatch) -> None:
    clear_model_env(monkeypatch)
    monkeypatch.setattr(
        streamlit_app,
        "_secret_data",
        lambda: {
            "langsmith": {
                "enabled": True,
                "api_key": "test-langsmith-key",
                "project": "intake-test",
            }
        },
    )

    assert streamlit_app._configure_langsmith() is True
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_API_KEY"] == "test-langsmith-key"
    assert os.environ["LANGSMITH_PROJECT"] == "intake-test"
    assert os.environ["LANGSMITH_HIDE_INPUTS"] == "true"
    assert os.environ["LANGSMITH_HIDE_OUTPUTS"] == "true"


def test_langsmith_tracing_is_off_by_default(monkeypatch) -> None:
    clear_model_env(monkeypatch)
    monkeypatch.setattr(streamlit_app, "_secret_data", lambda: {})

    assert streamlit_app._configure_langsmith() is False
    assert "LANGSMITH_TRACING" not in os.environ


def test_langsmith_tracing_fails_closed_without_an_api_key(monkeypatch) -> None:
    clear_model_env(monkeypatch)
    monkeypatch.setattr(
        streamlit_app,
        "_secret_data",
        lambda: {"langsmith": {"enabled": True}},
    )
    at = AppTest.from_function(render_langsmith_configuration).run()

    assert not at.exception
    assert any("LANGSMITH_API_KEY is missing" in item.value for item in at.error)
    assert os.environ["LANGSMITH_TRACING"] == "false"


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


def test_security_outcome_explains_simulated_incident_and_next_steps(monkeypatch) -> None:
    clear_model_env(monkeypatch)
    at = app()

    at.text_input(key="intake_email").set_value("ada@example.com")
    at.text_area(key="intake_text").set_value(
        "My laptop was stolen at the airport. It has customer data on it."
    )
    at.button(key="submit_request").click().run()
    at.selectbox(key="acting_role").set_value("admin").run()
    at.button(key="submit_decision").click().run()

    assert not at.exception
    state = at.session_state["current"]["state"]
    assert state["extraction"]["priority"] == "critical"
    assert state["resolution"]["action"] == "escalate_security"
    assert any(
        "A simulated security incident record was created." in item.value for item in at.success
    )
    assert any("Target queue:" in item.value for item in at.markdown)
    assert any("does not open a real incident" in item.value for item in at.info)


def test_reviewer_can_correct_labels_and_add_a_real_regression_case(
    monkeypatch,
    tmp_path: Path,
) -> None:
    clear_model_env(monkeypatch)
    base_app = app()
    review_config = streamlit_app.ReviewConfig(
        enabled=True,
        database_path=tmp_path / "reviews.sqlite",
        reviewer_emails=frozenset({"reviewer@example.com"}),
        oidc_configured=True,
    )
    service = base_app.session_state["service"]
    outcome = service.submit(
        requester_email="maya@example.com",
        text="My office chair is broken. Please replace it soon.",
    )
    outcome.state["extraction"]["category"] = "other"
    store = ReviewStore(review_config.database_path, service.settings)
    store.record_request(
        outcome,
        requester_email="maya@example.com",
        request_text="My office chair is broken. Please replace it soon.",
        provider="mock",
        model="heuristic-v1",
    )
    at = AppTest.from_function(
        render_review_queue,
        default_timeout=30,
        args=(service, review_config, "reviewer@example.com"),
    ).run()
    assert not at.exception

    decision_key = f"review_outcome_{outcome.request_id}"
    at.radio(key=decision_key).set_value("Add corrected labels to evaluation cases").run()
    at.selectbox(key=f"review_category_{outcome.request_id}").set_value("facilities")
    at.selectbox(key=f"review_priority_{outcome.request_id}").set_value("high")
    at.text_input(key=f"review_item_{outcome.request_id}").set_value("chair")
    at.button(key=f"review_save_{outcome.request_id}").click().run()

    assert not at.exception
    saved_cases = store.eval_cases()
    assert len(saved_cases) == 1
    assert saved_cases[0].gold.category.value == "facilities"
    assert saved_cases[0].gold.priority.value == "high"
    assert saved_cases[0].expected.route == "Facilities"
    assert store.pending_requests() == []
    reviewed = store.reviewed_requests()
    assert reviewed[0]["predicted"]["category"] == "other"
    assert reviewed[0]["case"].gold.category.value == "facilities"


def test_reviewer_workspace_displays_latest_eval_metrics(monkeypatch) -> None:
    clear_model_env(monkeypatch)
    base_app = app()
    report = {
        "provider": "mock",
        "model": "heuristic-v1",
        "n_cases": 120,
        "n_failures": 0,
        "generated_at": "2026-12-12T10:00:00+00:00",
        "metrics": {
            "extraction_field_accuracy": 0.99,
            "extraction_exact_match": 0.95,
            "policy_decision_accuracy": 0.98,
            "routing_accuracy": 0.98,
            "action_accuracy": 0.98,
            "approval_requirement_accuracy": 0.96,
            "risk_accuracy": 0.96,
            "execution_success_rate": 1.0,
            "human_review_rate": 0.25,
            "p50_latency_ms": 40.0,
            "p95_latency_ms": 80.0,
            "p99_latency_ms": 90.0,
            "cost_per_request_usd": 0.001,
            "total_cost_usd": 0.12,
            "verification_override_rate": 0.01,
            "fallback_ticket_rate": 0.0,
        },
        "by_category": {},
        "failures": [],
    }
    at = AppTest.from_function(
        render_evaluation_dashboard,
        default_timeout=30,
        args=(base_app.session_state["service"],),
    )
    at.session_state["review_eval_report"] = report

    at.run()

    assert not at.exception
    assert any(item.label == "Policy decisions" and item.value == "98.0%" for item in at.metric)
    assert any(item.label == "P95 latency (ms)" and item.value == "80.0" for item in at.metric)
    assert any("Cases needing attention (0)" in item.value for item in at.markdown)
    assert any("Meets the CI quality thresholds" in item.value for item in at.success)
