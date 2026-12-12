"""Streamlit entry point for the public Intake to Resolution demo.

Run locally::

    streamlit run streamlit_app.py

The app is a thin UI over ``WorkflowService``. It does not reimplement policy,
permissions, approvals, audit or evals; it only renders what the service returns.
Each browser session gets its own in-memory checkpointer and a temporary audit log,
so visitors never see each other's requests.
"""

from __future__ import annotations

import contextlib
import hashlib
import html
import json
import os
import sqlite3
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import streamlit as st
from pydantic import ValidationError

from intake_resolution.config import Settings, normalize_gemini_base_url
from intake_resolution.evals.runner import DEFAULT_THRESHOLDS, check_thresholds
from intake_resolution.graph import memory_checkpointer
from intake_resolution.models import (
    EMAIL_RE,
    Action,
    ApprovalDecision,
    Category,
    ExtractedRequest,
    Priority,
    Role,
    role_rank,
)
from intake_resolution.review import ReviewError, ReviewStore
from intake_resolution.service import (
    ApprovalNotAllowed,
    NotFoundError,
    WorkflowError,
    WorkflowOutcome,
    WorkflowService,
)

REPO_ROOT = Path(__file__).resolve().parent
EVAL_REPORT = REPO_ROOT / "data" / "eval_report.json"
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_BASE_URL = "https://api.openai.com/v1"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
GEMINI_DEFAULT_MODEL = "gemini-2.5-flash"
SHARED_KEY_DEFAULT_LIMIT = 10
SHARED_KEY_DEFAULT_MAX_CHARS = 1200
REAL_MODEL_MAX_CHARS = 4000
SESSION_REQUEST_LIMIT = 50

_CSS = """
<style>
html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}
.stApp { background: #f5f7fa; color: #172033; }
.block-container { padding-top: 1.4rem; padding-bottom: 3.5rem; max-width: 1120px; }

#MainMenu, footer, [data-testid="stStatusWidget"], [data-testid="stDecoration"],
[data-testid="stToolbar"], .stAppDeployButton { display: none !important; }

header[data-testid="stHeader"], [data-testid="stAppHeader"] { display: none !important; }

section[data-testid="stSidebar"] {
  background: #fff; border-right: 1px solid #e6eaf0;
}
section[data-testid="stSidebar"] .block-container { padding: 1.5rem 1rem; }

.ir-brand {
  display: flex; align-items: center; gap: .7rem; padding: .3rem 0 1.15rem;
  border-bottom: 1px solid #e6eaf0; margin-bottom: 1.5rem;
}
.ir-logo {
  width: 36px; height: 36px; border-radius: 10px; background: #174e63; color: #fff;
  display: flex; align-items: center; justify-content: center;
  font-weight: 700; font-size: .78rem; letter-spacing: -.02em;
}
.ir-brand-name { font-size: 1rem; font-weight: 650; color: #172033; line-height: 1.15; }
.ir-brand-sub { font-size: .75rem; color: #64748b; }

.ir-h1 { font-size: 1.8rem; font-weight: 650; color: #172033; letter-spacing: -.035em; }
.ir-sub { font-size: .95rem; color: #627084; margin-top: .3rem; max-width: 680px; }

.ir-badge {
  display: inline-flex; align-items: center; border-radius: 6px;
  padding: 1px 7px; margin: 0 4px 4px 0; font-size: .7rem; font-weight: 600;
  border: 1px solid transparent; white-space: nowrap;
}
.ir-neutral { background:#f8fafc; color:#475569; border-color:#e2e8f0; }
.ir-blue { background:#eff6ff; color:#1d4ed8; border-color:#dbeafe; }
.ir-green { background:#ecfdf5; color:#047857; border-color:#d1fae5; }
.ir-amber { background:#fffbeb; color:#b45309; border-color:#fde68a; }
.ir-red { background:#fef2f2; color:#b91c1c; border-color:#fecaca; }
.ir-purple { background:#eef2ff; color:#4338ca; border-color:#e0e7ff; }
[data-testid="stVerticalBlockBorderWrapper"] {
  border-color: #e2e8ef; border-radius: 12px; background: #fff;
  box-shadow: 0 2px 8px rgba(24, 39, 58, .035);
}
.stTextInput input, .stTextArea textarea {
  border: 1px solid #d8dee8; border-radius: 8px; background: #fff;
}
.stTextInput input:focus, .stTextArea textarea:focus {
  border-color: #32829a; box-shadow: 0 0 0 2px rgba(50, 130, 154, .12);
}
.stButton > button {
  min-height: 2.65rem; border-radius: 8px; font-weight: 600;
  border-color: #d8dee8; color: #243248;
}
.stButton > button[kind="primary"] {
  background: #17637a; border-color: #17637a; color: #fff;
}
.stButton > button[kind="primary"]:hover { background: #104e62; border-color: #104e62; }
.stTabs [data-baseweb="tab-list"] {
  gap: 1.3rem; border-bottom: 1px solid #e2e8ef;
}
.stTabs [data-baseweb="tab"] { font-weight: 600; color: #667387; }
.stTabs [aria-selected="true"] { color: #17637a; }
.ir-note { color: #647084; font-size: .82rem; line-height: 1.55; }
.ir-reference { color: #68768a; font-size: .78rem; margin-top: .55rem; }
@media (max-width: 760px) {
  .block-container { padding: 1rem 1rem 2.5rem; }
  .ir-h1 { font-size: 1.55rem; }
}
</style>
"""


@dataclass(frozen=True)
class ServerLLM:
    """Optional real-model credentials configured by the app owner."""

    api_key: str = ""
    model: str = DEFAULT_MODEL
    base_url: str = DEFAULT_BASE_URL

    @property
    def has_key(self) -> bool:
        return bool(self.api_key)


@dataclass(frozen=True)
class DemoConfig:
    """Cost guards for a shared server-side key."""

    shared_key_session_limit: int = SHARED_KEY_DEFAULT_LIMIT
    shared_key_max_chars: int = SHARED_KEY_DEFAULT_MAX_CHARS


@dataclass(frozen=True)
class ReviewConfig:
    enabled: bool
    database_path: Path
    reviewer_emails: frozenset[str]
    oidc_configured: bool
    oidc_provider: str | None = None

    @property
    def active(self) -> bool:
        return self.enabled and self.oidc_configured and bool(self.reviewer_emails)


@dataclass(frozen=True)
class ModelSelection:
    """The provider settings chosen for this browser session."""

    provider: str
    model: str
    base_url: str
    api_key: str
    shared: bool
    max_chars: int


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _first(*values: Any) -> str:
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return ""


def _positive_int(raw: Any, default: int) -> int:
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def _secret_data() -> dict[str, Any]:
    """Read Streamlit secrets without failing when no secrets file exists."""
    try:
        secrets = st.secrets
    except Exception:  # noqa: BLE001 - Streamlit raises a version-specific error.
        return {}
    try:
        return {str(key): secrets[key] for key in secrets}
    except Exception:  # noqa: BLE001 - defensive around a missing/invalid secret store.
        return {}


def _configure_langsmith() -> bool:
    config = _mapping(_secret_data().get("langsmith"))
    raw_enabled = config.get("enabled", os.getenv("LANGSMITH_TRACING", "false"))
    enabled = raw_enabled is True or str(raw_enabled).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if not enabled:
        if "enabled" in config:
            os.environ["LANGSMITH_TRACING"] = "false"
        return False

    api_key = _first(config.get("api_key"), os.getenv("LANGSMITH_API_KEY"))
    if not api_key:
        os.environ["LANGSMITH_TRACING"] = "false"
        st.error("LangSmith tracing is enabled but LANGSMITH_API_KEY is missing.")
        return False

    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = api_key
    project = _first(config.get("project"), os.getenv("LANGSMITH_PROJECT"))
    endpoint = _first(config.get("endpoint"), os.getenv("LANGSMITH_ENDPOINT"))
    if project:
        os.environ["LANGSMITH_PROJECT"] = project
    if endpoint:
        os.environ["LANGSMITH_ENDPOINT"] = endpoint

    # Request content can include personal or security-sensitive information.
    os.environ["LANGSMITH_HIDE_INPUTS"] = "true"
    os.environ["LANGSMITH_HIDE_OUTPUTS"] = "true"
    return True


def _read_demo_config() -> DemoConfig:
    data = _secret_data()
    demo = _mapping(data.get("demo"))
    return DemoConfig(
        shared_key_session_limit=_positive_int(
            _first(demo.get("shared_key_session_limit"), os.getenv("SHARED_KEY_SESSION_LIMIT")),
            SHARED_KEY_DEFAULT_LIMIT,
        ),
        shared_key_max_chars=_positive_int(
            _first(demo.get("shared_key_max_chars"), os.getenv("SHARED_KEY_MAX_CHARS")),
            SHARED_KEY_DEFAULT_MAX_CHARS,
        ),
    )


def _read_review_config() -> ReviewConfig:
    data = _secret_data()
    review = _mapping(data.get("review"))
    auth = _mapping(data.get("auth"))
    raw_emails = review.get("reviewer_emails", os.getenv("REVIEWER_EMAILS", ""))
    if isinstance(raw_emails, str):
        reviewer_emails = frozenset(
            item.strip().lower() for item in raw_emails.split(",") if item.strip()
        )
    elif isinstance(raw_emails, (list, tuple)):
        reviewer_emails = frozenset(str(item).strip().lower() for item in raw_emails if item)
    else:
        reviewer_emails = frozenset()

    auth_fields = {"redirect_uri", "cookie_secret"}
    provider_fields = {"client_id", "client_secret", "server_metadata_url"}
    oidc_configured = auth_fields.issubset(auth) and provider_fields.issubset(auth)
    oidc_provider = None
    if not oidc_configured and auth_fields.issubset(auth):
        for name, value in auth.items():
            provider = _mapping(value)
            if provider_fields.issubset(provider):
                oidc_configured = True
                oidc_provider = str(name)
                break

    raw_enabled = review.get("enabled", os.getenv("REVIEW_QUEUE_ENABLED", "false"))
    enabled = raw_enabled is True or str(raw_enabled).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    configured_path = _first(
        review.get("database_path"),
        os.getenv("REVIEW_DB_PATH"),
        str(REPO_ROOT / "runtime" / "review_queue.sqlite"),
    )
    database_path = Path(configured_path)
    if not database_path.is_absolute():
        database_path = REPO_ROOT / database_path
    return ReviewConfig(
        enabled=enabled,
        database_path=database_path,
        reviewer_emails=reviewer_emails,
        oidc_configured=oidc_configured,
        oidc_provider=oidc_provider,
    )


def _read_server_llm() -> ServerLLM:
    """Resolve the app owner's model key from Streamlit secrets or the environment."""
    data = _secret_data()
    llm = _mapping(data.get("llm"))
    gemini = _mapping(data.get("gemini"))
    gemini_key = _first(
        gemini.get("api_key"),
        gemini.get("gemini_api_key"),
        data.get("GEMINI_API_KEY"),
        data.get("GOOGLE_API_KEY"),
        os.getenv("GEMINI_API_KEY"),
        os.getenv("GOOGLE_API_KEY"),
    )
    api_key = _first(
        llm.get("api_key"),
        llm.get("llm_api_key"),
        data.get("OPENAI_API_KEY"),
        data.get("LLM_API_KEY"),
        os.getenv("OPENAI_API_KEY"),
        os.getenv("LLM_API_KEY"),
        gemini_key,
    )
    provider = _first(
        llm.get("provider"),
        gemini.get("provider"),
        data.get("LLM_PROVIDER"),
        os.getenv("LLM_PROVIDER"),
    ).lower()
    model = _first(
        llm.get("model"),
        llm.get("llm_model"),
        gemini.get("model"),
        data.get("LLM_MODEL"),
        data.get("GEMINI_MODEL"),
        os.getenv("LLM_MODEL"),
        os.getenv("GEMINI_MODEL"),
    )
    base_url = _first(
        llm.get("base_url"),
        llm.get("llm_base_url"),
        gemini.get("base_url"),
        data.get("LLM_BASE_URL"),
        os.getenv("LLM_BASE_URL"),
    )
    google_hosts = {
        "googleapis.com",
        "www.googleapis.com",
        "generativelanguage.googleapis.com",
    }
    base_host = urlsplit(base_url).hostname if base_url else None
    is_gemini = (
        provider in {"gemini", "google"}
        or base_host in google_hosts
        or (
            not provider
            and not base_url
            and (
                (bool(gemini_key) and api_key == gemini_key) or api_key.startswith(("AIza", "AQ."))
            )
        )
    )
    if is_gemini:
        model = model or GEMINI_DEFAULT_MODEL
        base_url = normalize_gemini_base_url(base_url or GEMINI_BASE_URL)
    else:
        model = model or DEFAULT_MODEL
        base_url = base_url or DEFAULT_BASE_URL
    return ServerLLM(api_key=api_key, model=model, base_url=base_url.rstrip("/"))


def _ensure_workdir() -> Path:
    workdir = st.session_state.get("workdir")
    if not isinstance(workdir, Path):
        workdir = Path(tempfile.mkdtemp(prefix="intake-streamlit-"))
        st.session_state["workdir"] = workdir
    return workdir


def _build_settings(
    workdir: Path,
    selection: ModelSelection,
    review_config: ReviewConfig,
) -> Settings:
    return Settings(
        data_dir=workdir,
        audit_path=workdir / "audit.jsonl",
        checkpoint_path=Path(":memory:"),
        eval_cases_path=REPO_ROOT / "data" / "eval_cases.jsonl",
        review_db_path=review_config.database_path,
        eval_report_path=(
            review_config.database_path.with_name("review_eval_report.json")
            if review_config.active
            else EVAL_REPORT
        ),
        llm_provider=selection.provider,
        llm_model=selection.model,
        llm_base_url=selection.base_url or DEFAULT_BASE_URL,
        llm_api_key=selection.api_key,
        llm_timeout_s=25.0 if selection.shared else 30.0,
        max_llm_retries=0 if selection.shared else 1,
        llm_json_mode="generativelanguage.googleapis.com" not in selection.base_url,
        request_max_chars=selection.max_chars,
    )


def _fingerprint(selection: ModelSelection, review_config: ReviewConfig) -> str:
    key_digest = (
        hashlib.sha256(selection.api_key.encode("utf-8")).hexdigest() if selection.api_key else ""
    )
    material = json.dumps(
        {
            "provider": selection.provider,
            "model": selection.model,
            "base_url": selection.base_url,
            "key": key_digest,
            "max_chars": selection.max_chars,
            "review_db_path": str(review_config.database_path),
        },
        sort_keys=True,
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _ensure_service(
    workdir: Path,
    selection: ModelSelection,
    review_config: ReviewConfig,
) -> WorkflowService:
    fingerprint = _fingerprint(selection, review_config)
    service = st.session_state.get("service")
    if (
        isinstance(service, WorkflowService)
        and st.session_state.get("service_fingerprint") == fingerprint
    ):
        return service
    had_current = isinstance(st.session_state.get("current"), dict)
    if isinstance(service, WorkflowService):
        with contextlib.suppress(Exception):
            service.close()
    service = WorkflowService(
        _build_settings(workdir, selection, review_config),
        checkpointer=memory_checkpointer(),
    )
    st.session_state["service"] = service
    st.session_state["service_fingerprint"] = fingerprint
    st.session_state["current"] = None
    st.session_state.pop("review_eval_report", None)
    st.session_state.pop("review_eval_report_source", None)
    if had_current:
        _set_flash("info", "Model settings updated. The current request was reset.")
    return service


def _outcome_dict(outcome: WorkflowOutcome) -> dict[str, Any]:
    return {
        "request_id": outcome.request_id,
        "status": outcome.status,
        "state": outcome.state,
        "interrupt": outcome.interrupt,
    }


def _badge(text: str, kind: str = "neutral") -> str:
    safe = html.escape(str(text))
    return f'<span class="ir-badge ir-{kind}">{safe}</span> '


def _set_flash(kind: str, message: str) -> None:
    st.session_state["flash"] = {"kind": kind, "message": message}


def _show_flash() -> None:
    flash = st.session_state.pop("flash", None)
    if not flash:
        return
    message = str(flash.get("message", ""))
    kind = str(flash.get("kind", "success"))
    if kind == "error":
        st.error(message)
    elif kind == "warning":
        st.warning(message)
    elif kind == "info":
        st.info(message)
    else:
        st.success(message)


def _reset_approval_state() -> None:
    """Reset approval widgets from inside a Streamlit callback."""
    st.session_state["approval_decision"] = "approve"
    st.session_state["approval_note"] = ""
    st.session_state.pop("approval_action", None)
    st.session_state["approval_reviewer"] = str(st.session_state.get("acting_role", "reviewer"))


def _sync_reviewer() -> None:
    st.session_state["approval_reviewer"] = str(st.session_state.get("acting_role", "reviewer"))


def _render_sidebar(server: ServerLLM, demo: DemoConfig) -> ModelSelection:
    if server.has_key:
        selection = ModelSelection(
            "openai",
            server.model,
            server.base_url,
            server.api_key,
            True,
            demo.shared_key_max_chars,
        )
    else:
        selection = ModelSelection("mock", "heuristic-v1", "", "", False, REAL_MODEL_MAX_CHARS)

    st.sidebar.markdown(
        '<div class="ir-brand"><div class="ir-logo">IT</div>'
        '<div><div class="ir-brand-name">IT Support</div>'
        '<div class="ir-brand-sub">Service desk</div></div></div>',
        unsafe_allow_html=True,
    )
    with st.sidebar.expander("Prototype controls", expanded=False):
        st.caption("Role switching is simulated for this prototype; it is not sign-in.")
        st.selectbox(
            "Simulate role",
            options=["employee", "reviewer", "admin"],
            key="acting_role",
            format_func=lambda value: {
                "employee": "Employee",
                "reviewer": "Reviewer",
                "admin": "Administrator",
            }[value],
            on_change=_sync_reviewer,
        )
    return selection


def _render_header() -> None:
    st.markdown(
        """
        <div class="ir-h1">How can we help?</div>
        <div class="ir-sub">Tell us what’s going on. We’ll route your request to the right support team.</div>
        """,
        unsafe_allow_html=True,
    )


def _start_new_request() -> None:
    st.session_state["current"] = None
    st.session_state["intake_email"] = ""
    st.session_state["intake_text"] = ""
    _reset_approval_state()


def _record_review_observation(
    service: WorkflowService,
    outcome: WorkflowOutcome,
    review_config: ReviewConfig,
    *,
    requester_email: str,
    request_text: str,
) -> str | None:
    if not review_config.active:
        return None
    try:
        ReviewStore(review_config.database_path, service.settings).record_request(
            outcome,
            requester_email=requester_email,
            request_text=request_text,
            provider=service.provider.name,
            model=service.provider.model,
        )
    except (OSError, sqlite3.Error) as exc:
        return f"Request processed, but it could not be saved to the review queue: {exc}"
    return None


def _submit_request(
    selection: ModelSelection,
    demo: DemoConfig,
    review_config: ReviewConfig,
) -> None:
    service = st.session_state.get("service")
    if not isinstance(service, WorkflowService):
        _set_flash("error", "Service unavailable. Try again.")
        return
    email = str(st.session_state.get("intake_email", "")).strip().lower()
    text = str(st.session_state.get("intake_text", "")).strip()
    if not EMAIL_RE.fullmatch(email):
        _set_flash("error", "Enter a valid requester email.")
        return
    if not text:
        _set_flash("error", "Enter a request.")
        return
    if len(text) > selection.max_chars:
        _set_flash(
            "error",
            f"Request is too long. Use {selection.max_chars:,} characters or fewer.",
        )
        return
    submitted = int(st.session_state.get("session_requests", 0))
    if submitted >= SESSION_REQUEST_LIMIT:
        _set_flash(
            "warning",
            "This session has reached its request limit. Refresh the page to continue.",
        )
        return
    if selection.shared:
        used = int(st.session_state.get("shared_calls", 0))
        if used >= demo.shared_key_session_limit:
            _set_flash(
                "error",
                "This session has reached its request limit. Refresh the page to continue.",
            )
            return
    try:
        outcome = service.submit(
            requester_email=email,
            text=text,
            role=Role(str(st.session_state.get("acting_role", "employee"))),
        )
    except (WorkflowError, ValidationError, ValueError) as exc:
        _set_flash("error", f"Could not process the request: {exc}")
        return
    review_error = _record_review_observation(
        service,
        outcome,
        review_config,
        requester_email=email,
        request_text=text,
    )
    st.session_state["current"] = _outcome_dict(outcome)
    st.session_state["session_requests"] = int(st.session_state.get("session_requests", 0)) + 1
    if selection.shared:
        st.session_state["shared_calls"] = int(st.session_state.get("shared_calls", 0)) + 1
    _reset_approval_state()
    if review_error:
        _set_flash("warning", review_error)
    elif outcome.status == "pending_approval":
        _set_flash("info", "Request submitted for review.")
    elif outcome.status == "resolved":
        _set_flash("success", "Request resolved.")
    else:
        _set_flash("info", f"Request {outcome.status.replace('_', ' ')}.")


def _resume_request(selection: ModelSelection, review_config: ReviewConfig) -> None:
    service = st.session_state.get("service")
    current = st.session_state.get("current")
    if not isinstance(service, WorkflowService) or not isinstance(current, dict):
        _set_flash("error", "No pending request to approve.")
        return
    request_id = str(current.get("request_id", ""))
    decision = str(st.session_state.get("approval_decision", "approve"))
    action = str(st.session_state.get("approval_action", "")) if decision == "edit" else None
    reviewer = str(st.session_state.get("approval_reviewer", "")).strip()
    note = str(st.session_state.get("approval_note", "")).strip()
    try:
        role = Role(str(st.session_state.get("acting_role", "reviewer")))
        approval = ApprovalDecision(
            decision=decision,
            action=Action(action) if action else None,
            note=note or None,
            reviewer=reviewer or role.value,
            role=role,
        )
    except (ValidationError, ValueError) as exc:
        _set_flash("error", f"Invalid decision: {exc}")
        return
    try:
        outcome = service.resume(request_id, approval)
    except ApprovalNotAllowed as exc:
        _set_flash("error", f"Not allowed: {exc}")
        return
    except (NotFoundError, WorkflowError) as exc:
        _set_flash("error", str(exc))
        return
    state = outcome.state
    review_error = _record_review_observation(
        service,
        outcome,
        review_config,
        requester_email=str(state.get("requester_email", "")),
        request_text=str(state.get("request_text", "")),
    )
    st.session_state["current"] = _outcome_dict(outcome)
    _reset_approval_state()
    if review_error:
        _set_flash("warning", review_error)
    else:
        _set_flash("success", "Decision recorded.")


def _render_submit_card(
    selection: ModelSelection,
    demo: DemoConfig,
    review_config: ReviewConfig,
) -> None:
    with st.container(border=True):
        st.markdown("#### Submit a request")
        st.caption("A few details help us get your request to the right team.")
        st.session_state.setdefault("intake_email", "")
        st.session_state.setdefault("intake_text", "")
        st.text_input(
            "Work email",
            key="intake_email",
            placeholder="you@company.com",
            help="We’ll use this to identify your request.",
        )
        st.text_area(
            "What do you need help with?",
            key="intake_text",
            height=170,
            max_chars=selection.max_chars,
            placeholder="Describe the issue, what you were trying to do, and when it started.",
        )
        st.caption("Please don’t include passwords, access tokens, or other sensitive credentials.")
        st.button(
            "Send to IT support",
            type="primary",
            key="submit_request",
            width="stretch",
            on_click=_submit_request,
            args=(selection, demo, review_config),
        )


def _render_pipeline(outcome: dict[str, Any]) -> None:
    state = _mapping(outcome.get("state"))
    status = str(outcome.get("status", "unknown"))
    request_id = str(outcome.get("request_id", ""))
    resolution = _mapping(state.get("resolution"))
    extraction = _mapping(state.get("extraction"))
    approval = _mapping(state.get("approval"))
    request_text = str(state.get("request_text") or "")

    if status == "pending_approval":
        st.warning("Your request needs a support reviewer before work can begin.")
    elif status == "resolved":
        if resolution.get("action") == "escalate_security" and not resolution.get("ticket_id"):
            st.success("A simulated security incident record was created.")
        elif resolution.get("ticket_id"):
            st.success("A support ticket was created for your request.")
        else:
            st.success("Your request has been processed.")
    elif status == "pending":
        st.warning("The requested action could not be completed; a follow-up ticket was created.")
    elif status == "rejected":
        if resolution.get("ticket_id"):
            st.warning("The proposed action was not approved; a follow-up ticket was created.")
        else:
            st.error("This request was not approved.")
    elif status == "error":
        st.error("We couldn’t complete the request. Please contact the service desk.")
    else:
        st.info("Your request has been received.")

    st.markdown(
        f'<div class="ir-reference">Reference: {html.escape(request_id)}</div>',
        unsafe_allow_html=True,
    )

    if extraction:
        st.markdown("#### Request details")
        st.write("**Summary:**", str(extraction.get("summary", "Not available")))
        details = st.columns(3)
        details[0].caption("Category")
        details[0].write(
            str(extraction.get("category", "Not classified")).replace("_", " ").title()
        )
        details[1].caption("Priority")
        details[1].write(str(extraction.get("priority", "Not set")).title())
        details[2].caption("Requester")
        details[2].write(str(extraction.get("requester", "Not available")))

    security_escalation = (
        resolution.get("action") == "escalate_security"
        and resolution.get("status") == "resolved"
        and not resolution.get("ticket_id")
    )
    if resolution.get("message"):
        st.markdown("#### What happened")
        if security_escalation:
            st.write("A simulated security incident record was created.")
        else:
            st.write(str(resolution["message"]))
    if resolution.get("ticket_id"):
        st.write("**Ticket reference:**", str(resolution["ticket_id"]))
        st.write("**Assigned queue:**", str(resolution.get("route", "Service Desk")))
        st.info(
            "Next: a support team would review this ticket and follow up. This prototype "
            "only stores a simulated ticket in memory; it does not create a ticket in a "
            "live service desk or notify a team."
        )
    elif resolution:
        action_label = (
            "Security escalation"
            if resolution.get("action") == "escalate_security"
            else str(resolution.get("action", "Not available")).replace("_", " ").title()
        )
        st.write("**Action:**", action_label)
        queue_label = "Target queue" if security_escalation else "Assigned queue"
        st.write(f"**{queue_label}:**", str(resolution.get("route", "Not available")))
        if security_escalation:
            st.info(
                "Next: in a live deployment, Security Operations would investigate and follow "
                "your incident-response process. This prototype does not open a real incident "
                "or notify that team."
            )
        else:
            st.info(
                "Next: this prototype has recorded a simulated result. No live IT system was "
                "changed and no team was notified."
            )
    elif approval:
        st.caption("A reviewer decision has been recorded; the request is still being processed.")

    _render_request_activity(request_id)

    if request_text:
        with st.expander("View your submitted request"):
            st.write(request_text)


def _render_request_activity(request_id: str) -> None:
    service = st.session_state.get("service")
    if not isinstance(service, WorkflowService) or not request_id:
        return

    activity: list[tuple[str, str, str]] = []
    for event in service.audit_for(request_id):
        event_type = str(event.get("event_type", ""))
        payload = _mapping(event.get("payload"))
        timestamp = str(event.get("timestamp", ""))
        display_time = f"{timestamp[:19]} UTC" if timestamp else ""

        if event_type == "request_received":
            label = "Request submitted"
            detail = str(payload.get("summary", "Request received"))
        elif event_type == "policy_decided":
            policy = _mapping(payload.get("policy"))
            label = "Support queue selected"
            detail = str(policy.get("route", "Support route selected"))
        elif event_type == "approval_requested":
            approval_request = _mapping(payload.get("approval"))
            label = "Reviewer approval requested"
            detail = f"Waiting for {approval_request.get('required_role', 'reviewer')} approval"
        elif event_type == "approval_resolved":
            decision = _mapping(payload.get("approval"))
            label = "Reviewer decision"
            detail = (
                f"{str(decision.get('decision', 'recorded')).title()} by "
                f"{decision.get('reviewer', 'reviewer')}"
            )
            if decision.get("note"):
                detail += f" — {decision['note']}"
        elif event_type == "auto_approved":
            label = "Policy decision"
            detail = "Approved automatically as a low-risk request"
        elif event_type == "tool_executed":
            tool = _mapping(payload.get("tool"))
            tool_name = str(tool.get("name", ""))
            if tool_name == "lookup_employee":
                continue
            result = _mapping(tool.get("result"))
            label = "Action performed"
            detail = str(result.get("message") or tool.get("error") or tool_name.replace("_", " "))
            if result.get("ticket_id"):
                detail += f" (ticket {result['ticket_id']})"
        elif event_type == "request_resolved":
            final_resolution = _mapping(payload.get("resolution"))
            label = "Request complete"
            detail = str(final_resolution.get("status", "finished")).replace("_", " ").title()
        else:
            continue

        activity.append((display_time, label, detail))

    if activity:
        with st.expander("Activity and decisions"):
            for timestamp, label, detail in activity:
                st.markdown(f"**{label}**")
                st.caption(f"{timestamp} · {detail}" if timestamp else detail)


def _render_approval(
    selection: ModelSelection,
    demo: DemoConfig,
    outcome: dict[str, Any],
    review_config: ReviewConfig,
) -> None:
    payload = _mapping(outcome.get("interrupt"))
    required_raw = str(payload.get("required_role") or "reviewer")
    acting_raw = str(st.session_state.get("acting_role", "employee"))
    acting = Role(acting_raw) if acting_raw in {item.value for item in Role} else Role.EMPLOYEE
    required = (
        Role(required_raw) if required_raw in {item.value for item in Role} else Role.REVIEWER
    )
    can_approve = acting in {Role.REVIEWER, Role.ADMIN} and role_rank(acting) >= role_rank(required)

    st.markdown("#### Approval required")
    st.markdown(
        _badge(f"{required.value.title()} approval", "neutral")
        + _badge(f"Signed in as {acting.value.title()}", "neutral"),
        unsafe_allow_html=True,
    )
    if not can_approve:
        st.caption(
            f"Switch to {required.value.title()} or Administrator in the sidebar to approve."
        )
    decision = st.radio(
        "Decision",
        options=["approve", "edit", "reject"],
        horizontal=True,
        format_func=lambda value: value.title(),
        key="approval_decision",
        disabled=not can_approve,
    )
    if decision == "edit":
        allowed = [str(item) for item in (payload.get("allowed_actions") or [])]
        if allowed:
            if st.session_state.get("approval_action") not in allowed:
                st.session_state["approval_action"] = payload.get("final_action") or allowed[0]
            st.selectbox(
                "Action",
                options=allowed,
                key="approval_action",
                disabled=not can_approve,
            )
    st.session_state.setdefault("approval_reviewer", acting.value)
    st.text_input(
        "Reviewer",
        key="approval_reviewer",
        max_chars=120,
        disabled=not can_approve,
    )
    st.text_input(
        "Note",
        key="approval_note",
        max_chars=1000,
        disabled=not can_approve,
    )
    st.button(
        "Submit decision",
        type="primary",
        key="submit_decision",
        width="stretch",
        disabled=not can_approve,
        on_click=_resume_request,
        args=(selection, review_config),
    )
    if selection.shared:
        used = int(st.session_state.get("shared_calls", 0))
        if used >= demo.shared_key_session_limit:
            st.caption("Request limit reached. This decision uses the stored proposal.")


def _render_pipeline_card(
    selection: ModelSelection,
    demo: DemoConfig,
    review_config: ReviewConfig,
) -> None:
    with st.container(border=True):
        st.markdown("#### Request status")
        outcome = st.session_state.get("current")
        if not isinstance(outcome, dict):
            st.markdown(
                '<p class="ir-note">After you send a request, its reference and next steps '
                "will appear here.</p>",
                unsafe_allow_html=True,
            )
            return
        _render_pipeline(outcome)
        if outcome.get("interrupt"):
            acting = str(st.session_state.get("acting_role", "employee"))
            if acting in {Role.REVIEWER.value, Role.ADMIN.value}:
                st.divider()
                st.caption("Prototype only: approval uses a simulated role, not a real sign-in.")
                _render_approval(selection, demo, outcome, review_config)
            else:
                st.caption(
                    "This prototype keeps approvals in the current session. "
                    "A real deployment needs an authenticated reviewer handoff."
                )
        st.button(
            "Submit another request",
            key="start_another_request",
            on_click=_start_new_request,
        )


def _render_workbench(
    selection: ModelSelection,
    demo: DemoConfig,
    review_config: ReviewConfig,
) -> None:
    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        _render_submit_card(selection, demo, review_config)
    with right:
        _render_pipeline_card(selection, demo, review_config)


def _reviewer_identity(config: ReviewConfig) -> str | None:
    if not config.enabled:
        st.info(
            "The shared review queue is disabled. Enable it in Streamlit secrets to collect requests."
        )
        return None
    if not config.reviewer_emails:
        st.error("Review queue access is disabled until reviewer_emails are configured.")
        return None
    if not config.oidc_configured:
        st.error("Review queue access is disabled until an OIDC provider is configured.")
        return None
    if not st.user.is_logged_in:
        st.button(
            "Sign in to review requests",
            type="primary",
            on_click=st.login,
            args=(config.oidc_provider,) if config.oidc_provider else (),
            key="review_login",
        )
        return None

    email = str(st.user.get("email", "")).strip().lower()
    if email not in config.reviewer_emails:
        st.error("Your signed-in account is not on the reviewer allowlist.")
        st.button("Sign out", on_click=st.logout, key="review_unauthorized_logout")
        return None

    st.caption(f"Signed in as reviewer: {email}")
    st.button("Sign out", on_click=st.logout, key="review_logout")
    return email


def _render_review_queue(
    service: WorkflowService,
    review_config: ReviewConfig,
    reviewer_email: str,
) -> None:
    st.markdown("### Requests awaiting review")
    st.caption(
        "Compare each request with the system's interpretation. Correct the expected labels "
        "before adding a real request to future evaluations."
    )

    try:
        store = ReviewStore(review_config.database_path, service.settings)
        requests = store.pending_requests()
        reviewed_cases = store.eval_cases()
        reviewed_requests = store.reviewed_requests()
    except (OSError, sqlite3.Error, ValueError) as exc:
        st.error(f"Could not open the review database: {exc}")
        return

    st.caption(f"{len(requests)} request{'s' if len(requests) != 1 else ''} waiting")
    if requests:
        request_ids = [str(item["request_id"]) for item in requests]
        selected_id = st.selectbox(
            "Request to review",
            options=request_ids,
            format_func=lambda request_id: next(
                (
                    f"{request_id} · {item['requester_email']} · {str(item['request_text'])[:55]}"
                    for item in requests
                    if item["request_id"] == request_id
                ),
                request_id,
            ),
            key="review_request_id",
        )
        selected = next(item for item in requests if item["request_id"] == selected_id)
        state = _mapping(selected.get("state"))
        extraction = _mapping(state.get("extraction"))
        proposal = _mapping(state.get("proposal"))
        policy = _mapping(state.get("policy"))
        with st.container(border=True):
            st.markdown("#### Request details")
            st.caption(f"{selected['requester_email']} · received {selected['submitted_at']}")
            st.write(selected["request_text"])
            if state.get("error"):
                st.warning(f"Automated processing issue: {state['error']}")
            st.markdown("#### Current interpretation")
            details = st.columns(2)
            details[0].markdown(f"**Category**  \n{extraction.get('category', 'Not identified')}")
            details[1].markdown(f"**Priority**  \n{extraction.get('priority', 'Not identified')}")
            if extraction.get("summary"):
                st.markdown(f"**Summary**  \n{extraction['summary']}")
            if extraction.get("item"):
                st.markdown(f"**Item**  \n{extraction['item']}")
            if extraction.get("application"):
                st.markdown(f"**Application**  \n{extraction['application']}")
            if proposal.get("action"):
                st.caption(f"Suggested next step: {proposal['action']}")
            if policy.get("route"):
                st.caption(f"Assigned team: {policy['route']}")

        st.markdown("#### Verified expected labels")
        st.caption(
            "The current model labels are shown above. Confirm or correct these expected "
            "labels below; the expected policy decision is calculated from them."
        )
        category_values = [item.value for item in Category]
        priority_values = [item.value for item in Priority]
        initial_category = str(extraction.get("category", Category.OTHER.value))
        initial_priority = str(extraction.get("priority", Priority.MEDIUM.value))
        decision = st.radio(
            "Review decision",
            options=[
                "Add corrected labels to evaluation cases",
                "Mark reviewed without adding",
            ],
            key=f"review_outcome_{selected_id}",
        )
        gold: ExtractedRequest | None = None
        if decision == "Add corrected labels to evaluation cases":
            with st.form(f"review_labels_{selected_id}"):
                category = st.selectbox(
                    "Correct category",
                    category_values,
                    key=f"review_category_{selected_id}",
                    index=(
                        category_values.index(initial_category)
                        if initial_category in category_values
                        else category_values.index(Category.OTHER.value)
                    ),
                )
                priority = st.selectbox(
                    "Correct priority",
                    priority_values,
                    key=f"review_priority_{selected_id}",
                    index=(
                        priority_values.index(initial_priority)
                        if initial_priority in priority_values
                        else priority_values.index(Priority.MEDIUM.value)
                    ),
                )
                summary = st.text_input(
                    "Correct summary",
                    value=str(extraction.get("summary") or selected["request_text"])[:500],
                    max_chars=500,
                    key=f"review_summary_{selected_id}",
                )
                item = st.text_input(
                    "Item (optional)",
                    value=str(extraction.get("item") or ""),
                    max_chars=80,
                    key=f"review_item_{selected_id}",
                )
                application = st.text_input(
                    "Application (optional)",
                    value=str(extraction.get("application") or ""),
                    max_chars=80,
                    key=f"review_application_{selected_id}",
                )
                asset_id = st.text_input(
                    "Asset ID (optional)",
                    value=str(extraction.get("asset_id") or ""),
                    max_chars=40,
                    key=f"review_asset_id_{selected_id}",
                )
                st.caption(
                    "Saving creates a regression case. Future evaluation runs compare the "
                    "agent's result with these reviewer-verified labels."
                )
                submitted = st.form_submit_button(
                    "Save labels and add regression case",
                    type="primary",
                    key=f"review_save_{selected_id}",
                )
            if submitted:
                try:
                    gold = ExtractedRequest(
                        requester=str(selected["requester_email"]),
                        category=Category(category),
                        priority=Priority(priority),
                        summary=summary,
                        item=item or None,
                        application=application or None,
                        asset_id=asset_id or None,
                        confidence=1.0,
                    )
                    saved_case = store.review_request(
                        selected_id,
                        reviewer_email=reviewer_email,
                        gold=gold,
                    )
                    if saved_case is None:
                        raise ReviewError("Corrected labels were not saved as an evaluation case.")
                except (ReviewError, ValidationError, sqlite3.Error, ValueError) as exc:
                    st.error(f"Could not save this review: {exc}")
                else:
                    _set_flash(
                        "success",
                        "Verified labels saved. This real request is now a regression case "
                        "for future evaluation runs.",
                    )
                    st.rerun()
        elif st.button("Mark reviewed without saving", key=f"review_done_{selected_id}"):
            try:
                store.review_request(selected_id, reviewer_email=reviewer_email, gold=None)
            except (ReviewError, sqlite3.Error) as exc:
                st.error(f"Could not save this review: {exc}")
            else:
                _set_flash(
                    "success", "Request marked as reviewed without adding it to evaluations."
                )
                st.rerun()
    else:
        st.success("No requests are waiting for review.")

    st.divider()
    st.markdown("### Requests added to evaluations")
    st.caption(f"{len(reviewed_requests)} reviewer-verified real request(s) saved")
    if reviewed_requests:
        reviewed_rows = [
            {
                "Request": item["request_text"],
                "Model category": str(
                    _mapping(item["predicted"]).get("category") or "Not available"
                )
                .replace("_", " ")
                .title(),
                "Verified category": item["case"].gold.category.value.replace("_", " ").title(),
                "Model priority": str(
                    _mapping(item["predicted"]).get("priority") or "Not available"
                ).title(),
                "Verified priority": item["case"].gold.priority.value.title(),
                "Expected route": item["case"].expected.route,
                "Expected action": (
                    item["case"].expected.default_action.value.replace("_", " ").title()
                ),
                "Human approval": (
                    item["case"].expected.approver_role.value.title()
                    if item["case"].expected.approver_role
                    else "Not required"
                ),
                "Reviewer": item["reviewer_email"],
            }
            for item in reviewed_requests
        ]
        st.dataframe(reviewed_rows, width="stretch", hide_index=True)
        reviewed_jsonl = "\n".join(case.model_dump_json() for case in reviewed_cases) + "\n"
        st.download_button(
            "Download regression cases",
            data=reviewed_jsonl,
            file_name="reviewed_regression_cases.jsonl",
            mime="application/x-ndjson",
            key="download_reviewed_cases",
        )


def _render_evaluation_dashboard(service: WorkflowService) -> None:
    st.markdown("### Agent evaluation")
    st.caption(
        "Run the current model against the synthetic baseline plus reviewer-verified real "
        "requests. Scores show how often the agent matches the expected labels and policy."
    )
    if os.getenv("LANGSMITH_TRACING", "").strip().lower() == "true":
        st.caption(
            "LangSmith tracing is enabled for workflow runs. Trace inputs and outputs are hidden."
        )
    st.warning(
        "Running the full evaluation makes model calls for every case and may incur API cost."
    )
    if st.button("Run evaluation now", type="primary", key="run_review_evaluation"):
        with st.spinner("Running the evaluation suite..."):
            try:
                report = service.run_evals()
            except (OSError, ValueError, RuntimeError) as exc:
                st.error(f"Evaluation could not be completed: {exc}")
            else:
                st.session_state["review_eval_report"] = report
                st.session_state["review_eval_report_source"] = "Latest run"
                st.success(
                    f"Evaluation finished: {report['n_cases']} cases, "
                    f"{report['n_failures']} mismatches."
                )

    report = st.session_state.get("review_eval_report")
    report_source = str(
        st.session_state.get("review_eval_report_source", "Saved evaluation report")
    )
    if not isinstance(report, dict):
        try:
            report = service.get_eval_report()
        except NotFoundError:
            if not EVAL_REPORT.exists():
                st.info("No evaluation report yet. Run an evaluation to see current performance.")
                return
            try:
                report = json.loads(EVAL_REPORT.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                st.error(f"Could not read the committed baseline report: {exc}")
                return
            report_source = "Committed mock baseline"
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            st.error(f"Could not read the latest evaluation report: {exc}")
            return

    st.caption(
        f"Model: {report.get('provider', 'unknown')} / {report.get('model', 'unknown')} · "
        f"{report.get('n_cases', 0)} cases · "
        f"Generated: {report.get('generated_at', 'unknown')} · {report_source}"
    )
    if report_source == "Committed mock baseline":
        st.info(
            "This is the saved mock-model baseline, not a fresh run of the currently selected model."
        )

    metrics = _mapping(report.get("metrics"))
    metric_labels = (
        ("extraction_field_accuracy", "Extraction fields", "percent"),
        ("extraction_exact_match", "Exact extraction", "percent"),
        ("summary_overlap", "Summary similarity", "percent"),
        ("policy_decision_accuracy", "Policy decisions", "percent"),
        ("routing_accuracy", "Correct routing", "percent"),
        ("action_accuracy", "Correct action", "percent"),
        ("approval_requirement_accuracy", "Approval requirements", "percent"),
        ("risk_accuracy", "Risk classification", "percent"),
        ("execution_success_rate", "Execution success", "percent"),
        ("human_review_rate", "Sent for review", "percent"),
        ("auto_resolution_rate", "Auto-resolved", "percent"),
        ("verification_override_rate", "Policy overrides", "percent"),
        ("fallback_ticket_rate", "Fallback tickets", "percent"),
        ("p50_latency_ms", "Median latency (ms)", "number"),
        ("p95_latency_ms", "P95 latency (ms)", "number"),
        ("p99_latency_ms", "P99 latency (ms)", "number"),
        ("mean_latency_ms", "Mean latency (ms)", "number"),
        ("cost_per_request_usd", "Cost per request", "currency"),
        ("total_cost_usd", "Total eval cost", "currency"),
        ("total_prompt_tokens", "Prompt tokens", "integer"),
        ("total_completion_tokens", "Completion tokens", "integer"),
        ("policy_engine_sanity", "Policy consistency", "percent"),
    )
    for offset in range(0, len(metric_labels), 4):
        columns = st.columns(4)
        for column, (key, label, display_type) in zip(
            columns, metric_labels[offset : offset + 4], strict=False
        ):
            value = float(metrics.get(key, 0.0))
            if display_type == "percent":
                display = f"{value:.1%}"
            elif display_type == "currency":
                display = f"${value:.6f}"
            elif display_type == "integer":
                display = f"{value:,.0f}"
            else:
                display = f"{value:,.1f}"
            column.metric(label, display)
    st.caption(
        "Policy consistency checks the dataset against the policy engine itself; it is not "
        "a measure of model quality."
    )
    threshold_problems = check_thresholds(report, DEFAULT_THRESHOLDS)
    if threshold_problems:
        st.warning("Below CI quality thresholds: " + "; ".join(threshold_problems))
    else:
        st.success("Meets the CI quality thresholds for extraction, policy, and routing.")

    for group_key, group_label, dimension in (
        ("by_category", "request category", "Category"),
        ("by_priority", "request priority", "Priority"),
    ):
        with st.expander(f"Breakdown by {group_label}"):
            groups = _mapping(report.get(group_key))
            if groups:
                rows = [
                    {
                        dimension: group.replace("_", " ").title(),
                        "Cases": values.get("count", 0),
                        "Extraction": f"{float(values.get('extraction_exact_match', 0)):.1%}",
                        "Policy": f"{float(values.get('policy_decision_accuracy', 0)):.1%}",
                        "Routing": f"{float(values.get('routing_accuracy', 0)):.1%}",
                        "Actions": f"{float(values.get('action_accuracy', 0)):.1%}",
                        "Approval": (
                            f"{float(values.get('approval_requirement_accuracy', 0)):.1%}"
                        ),
                        "Risk": f"{float(values.get('risk_accuracy', 0)):.1%}",
                    }
                    for group, raw_values in sorted(groups.items())
                    if (values := _mapping(raw_values))
                ]
                st.dataframe(rows, width="stretch", hide_index=True)
            else:
                st.info(f"This report does not include a breakdown by {group_label}.")

    failures = report.get("failures") or []
    st.markdown(f"#### Cases needing attention ({len(failures)})")
    if failures:
        failure_rows = [
            {
                "Case": failure.get("case_id", ""),
                "Mismatch": ", ".join(failure.get("failure_types", [])),
                "Request": failure.get("request_text", ""),
                "Expected category": _mapping(failure.get("gold")).get("category", ""),
                "Actual category": _mapping(failure.get("predicted")).get("category", ""),
                "Expected priority": _mapping(failure.get("gold")).get("priority", ""),
                "Actual priority": _mapping(failure.get("predicted")).get("priority", ""),
                "Expected route": _mapping(failure.get("expected")).get("route", ""),
                "Actual route": failure.get("actual_route", ""),
            }
            for failure in failures
        ]
        st.dataframe(failure_rows, width="stretch", hide_index=True)
    else:
        st.success("No mismatches in this evaluation run.")


def _render_reviewer_workspace(
    service: WorkflowService,
    review_config: ReviewConfig,
) -> None:
    st.markdown("### Reviewer workspace")
    reviewer_email = _reviewer_identity(review_config)
    if reviewer_email is None:
        return

    review_tab, evaluation_tab = st.tabs(["Review requests", "Evaluation metrics"])
    with review_tab:
        _render_review_queue(service, review_config, reviewer_email)
    with evaluation_tab:
        _render_evaluation_dashboard(service)


def main() -> None:
    st.set_page_config(
        page_title="IT Service Desk",
        page_icon=str(REPO_ROOT / "assets" / "favicon.png"),
        layout="wide",
    )
    st.markdown(_CSS, unsafe_allow_html=True)
    _configure_langsmith()
    server = _read_server_llm()
    demo = _read_demo_config()
    review_config = _read_review_config()
    workdir = _ensure_workdir()
    selection = _render_sidebar(server, demo)
    service = _ensure_service(workdir, selection, review_config)
    _show_flash()

    if review_config.active:
        request_tab, reviewer_tab = st.tabs(["Submit a request", "Reviewer workspace"])
        with request_tab:
            _render_header()
            _render_workbench(selection, demo, review_config)
        with reviewer_tab:
            _render_reviewer_workspace(service, review_config)
    else:
        _render_header()
        _render_workbench(selection, demo, review_config)


if __name__ == "__main__":
    main()
