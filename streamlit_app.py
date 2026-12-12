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
.stApp { background: #ffffff; }
.block-container { padding-top: 1.1rem; padding-bottom: 4rem; max-width: 1180px; }

#MainMenu, footer, [data-testid="stStatusWidget"], [data-testid="stDecoration"],
[data-testid="stToolbar"], .stAppDeployButton { display: none !important; }

header[data-testid="stHeader"], [data-testid="stAppHeader"] { display: none !important; }

section[data-testid="stSidebar"] {
  background: #f8fafc; border-right: 1px solid #e2e8f0;
}
section[data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }

.ir-brand {
  display: flex; align-items: center; gap: .7rem; padding-bottom: 1rem;
  border-bottom: 1px solid #e2e8f0; margin-bottom: 1.3rem;
}
.ir-logo {
  width: 34px; height: 34px; border-radius: 9px; background: #0f172a; color: #fff;
  display: flex; align-items: center; justify-content: center;
  font-weight: 700; font-size: .8rem; letter-spacing: -.02em;
}
.ir-brand-name { font-size: 1.02rem; font-weight: 600; color: #0f172a; line-height: 1.15; }
.ir-brand-sub { font-size: .75rem; color: #64748b; }

.ir-h1 { font-size: 1.55rem; font-weight: 600; color: #0f172a; letter-spacing: -.02em; }
.ir-sub { font-size: .9rem; color: #64748b; margin-top: .2rem; }

.ir-stage { display: flex; align-items: baseline; justify-content: space-between; gap: .75rem; margin: .1rem 0 .5rem; }
.ir-stage > span:first-child {
  font-size: .7rem; font-weight: 600; letter-spacing: .08em;
  text-transform: uppercase; color: #64748b;
}
.ir-stage-meta { font-size: .7rem; color: #94a3b8; }

.ir-run { display: flex; align-items: center; justify-content: space-between; gap: .75rem; margin-bottom: .8rem; }
.ir-run-id { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: .8rem; color: #334155; }

.ir-side-label {
  font-size: .7rem; font-weight: 600; letter-spacing: .08em;
  text-transform: uppercase; color: #94a3b8; margin: .1rem 0 .4rem;
}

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
.ir-coral { background:#fef2f2; color:#b91c1c; border-color:#fecaca; }

[data-testid="stVerticalBlockBorderWrapper"] { border-color: #e2e8f0; border-radius: 10px; }
[data-testid="stMetricLabel"] p { font-size: .72rem !important; color: #64748b; }
[data-testid="stMetricValue"] { font-size: 1.35rem; color: #0f172a; font-weight: 600; }
.stButton > button { border-radius: 8px; font-weight: 500; }
.stButton > button[kind="primary"] { background: #0f172a; border-color: #0f172a; }
.stButton > button[kind="primary"]:hover { background: #1e293b; border-color: #1e293b; }
.stTabs [data-baseweb="tab-list"] { gap: 1.6rem; border-bottom: 1px solid #e2e8f0; }
.stTabs [data-baseweb="tab"] { font-weight: 500; color: #64748b; }
.stTabs [aria-selected="true"] { color: #0f172a; }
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

    @property
    def label(self) -> str:
        if "generativelanguage" in self.base_url:
            return f"Gemini · {self.model}"
        if "openai.com" in self.base_url:
            return f"OpenAI · {self.model}"
        return self.model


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
    source: str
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
    st.session_state.pop("audit_verification", None)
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


def _stage(title: str, meta: str = "") -> None:
    meta_html = f'<span class="ir-stage-meta">{html.escape(meta)}</span>' if meta else ""
    st.markdown(
        f'<div class="ir-stage"><span>{html.escape(title)}</span>{meta_html}</div>',
        unsafe_allow_html=True,
    )


def _risk_kind(risk: str) -> str:
    return {
        "low": "green",
        "medium": "amber",
        "high": "red",
        "critical": "coral",
    }.get(risk, "neutral")


def _status_kind(status: str) -> str:
    return {
        "resolved": "green",
        "pending": "amber",
        "pending_approval": "amber",
        "rejected": "red",
        "error": "red",
        "approved": "green",
    }.get(status, "neutral")


def _pct(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{number * 100:.1f}%"


def _score(value: Any) -> float:
    try:
        return min(1.0, max(0.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _money(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    return "$0" if number == 0 else f"${number:.6f}"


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
    st.sidebar.markdown('<div class="ir-side-label">Workspace</div>', unsafe_allow_html=True)
    st.sidebar.selectbox(
        "Signed in as",
        options=["employee", "reviewer", "admin"],
        key="acting_role",
        format_func=lambda value: {
            "employee": "Employee",
            "reviewer": "Reviewer",
            "admin": "Administrator",
        }[value],
        on_change=_sync_reviewer,
    )
    st.sidebar.divider()

    if server.has_key:
        selection = ModelSelection(
            "openai",
            server.model,
            server.base_url,
            server.api_key,
            "configured",
            True,
            demo.shared_key_max_chars,
        )
        st.sidebar.markdown('<div class="ir-side-label">Model</div>', unsafe_allow_html=True)
        st.sidebar.caption(server.label)
        used = int(st.session_state.get("shared_calls", 0))
        st.sidebar.caption(f"{used} of {demo.shared_key_session_limit} requests used")
        return selection

    st.sidebar.markdown('<div class="ir-side-label">Model</div>', unsafe_allow_html=True)
    st.sidebar.caption("Deterministic engine")
    with st.sidebar.expander("Connect a model", expanded=False):
        visitor_key = st.text_input("API key", type="password", key="visitor_api_key")
        st.session_state.setdefault("model_name", DEFAULT_MODEL)
        st.session_state.setdefault("base_url", DEFAULT_BASE_URL)
        model = st.text_input("Model", key="model_name")
        base_url = st.text_input("Base URL", key="base_url")
        st.caption("Leave the key blank to keep the deterministic engine.")
    return _resolve_model(server, visitor_key, model, base_url)


def _resolve_model(
    server: ServerLLM, visitor_key: str, model: str, base_url: str
) -> ModelSelection:
    key = visitor_key.strip()
    if not key:
        return ModelSelection(
            "mock", "heuristic-v1", "", "", "mock (no key)", False, REAL_MODEL_MAX_CHARS
        )
    resolved_model = model.strip() or server.model
    resolved_base = (base_url.strip() or server.base_url).rstrip("/")
    if key.startswith(("AIza", "AQ.")):
        if resolved_base == DEFAULT_BASE_URL:
            resolved_model = GEMINI_DEFAULT_MODEL
            resolved_base = GEMINI_BASE_URL
        else:
            resolved_base = normalize_gemini_base_url(resolved_base)
    return ModelSelection(
        "openai",
        resolved_model,
        resolved_base,
        key,
        "your key",
        False,
        REAL_MODEL_MAX_CHARS,
    )


def _render_header() -> None:
    st.markdown(
        """
        <div class="ir-brand">
          <div class="ir-logo">IT</div>
          <div>
            <div class="ir-brand-name">IT Service Desk</div>
            <div class="ir-brand-sub">Employee support</div>
          </div>
        </div>
        <div class="ir-h1">Service requests</div>
        <div class="ir-sub">Submit, review, and resolve employee IT requests.</div>
        """,
        unsafe_allow_html=True,
    )


def _apply_sample(sample: dict[str, str]) -> None:
    st.session_state["intake_email"] = sample["requester_email"]
    st.session_state["intake_text"] = sample["text"]
    st.session_state["current"] = None
    _reset_approval_state()


def _pick_sample(samples: list[dict[str, str]]) -> None:
    index = st.session_state.get("sample_select")
    if index is None:
        return
    _apply_sample(samples[index])
    st.session_state["sample_select"] = None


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
    service: WorkflowService,
    selection: ModelSelection,
    demo: DemoConfig,
    review_config: ReviewConfig,
) -> None:
    with st.container(border=True):
        st.markdown("#### New request")
        st.session_state.setdefault("intake_email", "maya@example.com")
        st.session_state.setdefault(
            "intake_text",
            "My office chair is broken. Can I get a new one? No rush.",
        )
        st.text_input("Requester email", key="intake_email")
        st.text_area(
            "Description",
            key="intake_text",
            height=140,
            max_chars=selection.max_chars,
        )
        st.button(
            "Submit request",
            type="primary",
            key="submit_request",
            width="stretch",
            on_click=_submit_request,
            args=(selection, demo, review_config),
        )
        st.divider()
        samples = service.demo_samples()
        st.selectbox(
            "Load an example",
            options=list(range(len(samples))),
            format_func=lambda index: samples[index]["label"],
            index=None,
            placeholder="Choose an example request",
            key="sample_select",
            on_change=_pick_sample,
            args=(samples,),
        )


def _render_pipeline(outcome: dict[str, Any]) -> None:
    state = _mapping(outcome.get("state"))
    interrupt = _mapping(outcome.get("interrupt"))
    status = str(outcome.get("status", "unknown"))
    request_id = str(outcome.get("request_id", ""))
    extraction = _mapping(state.get("extraction")) or _mapping(interrupt.get("extraction"))
    policy = _mapping(state.get("policy")) or _mapping(interrupt.get("policy"))
    proposal = _mapping(state.get("proposal")) or _mapping(interrupt.get("proposal"))
    verification = _mapping(state.get("verification")) or _mapping(interrupt.get("verification"))
    approval = _mapping(state.get("approval"))
    resolution = _mapping(state.get("resolution"))
    requester = str(state.get("requester_email") or interrupt.get("requester") or "")
    request_text = str(state.get("request_text") or interrupt.get("request_text") or "")

    st.markdown(
        f'<div class="ir-run"><span class="ir-run-id">{html.escape(request_id)}</span>'
        + _badge(status.replace("_", " "), _status_kind(status))
        + "</div>",
        unsafe_allow_html=True,
    )

    _stage("Intake", "Authenticated")
    if requester:
        st.markdown(f"**{html.escape(requester)}**")
    if request_text:
        preview = request_text[:400] + ("…" if len(request_text) > 400 else "")
        st.write(preview)

    if extraction:
        st.divider()
        _stage("Extraction", "Model")
        category = str(extraction.get("category", "—"))
        priority = str(extraction.get("priority", "—"))
        confidence = extraction.get("confidence")
        st.markdown(
            _badge(category, "neutral")
            + _badge(f"{priority} priority", _risk_kind(priority))
            + _badge(f"{_pct(confidence)} confidence", "neutral"),
            unsafe_allow_html=True,
        )
        columns = st.columns(3)
        columns[0].metric("Item", extraction.get("item") or "—")
        columns[1].metric("Application", extraction.get("application") or "—")
        columns[2].metric("Asset", extraction.get("asset_id") or "—")
        summary = str(extraction.get("summary", ""))
        if summary:
            st.caption(summary)
        if _score(confidence) == 0.0:
            st.warning("Fallback extraction. Check the API key or provider settings.")

    if policy:
        st.divider()
        _stage("Policy", "Rules")
        approver = policy.get("approver_role")
        risk = str(policy.get("risk", "—"))
        st.markdown(
            _badge(f"Route: {policy.get('route', '—')}", "neutral")
            + _badge(f"Risk: {risk}", _risk_kind(risk))
            + _badge(
                f"Approver: {approver}" if approver else "Auto-approved",
                "neutral" if approver else "green",
            ),
            unsafe_allow_html=True,
        )
        allowed = policy.get("allowed_actions") or []
        if allowed:
            st.caption("Allowed actions · " + ", ".join(str(action) for action in allowed))
        reasons = policy.get("reasons") or []
        for reason in reasons:
            st.caption(str(reason))

    if proposal:
        st.divider()
        _stage("Proposal", "Model")
        st.markdown(
            _badge(str(proposal.get("action", "—")), "neutral")
            + _badge(f"{_pct(proposal.get('confidence'))} confidence", "neutral"),
            unsafe_allow_html=True,
        )
        st.write(str(proposal.get("rationale", "")))

    if verification:
        st.divider()
        overrides = verification.get("overrides") or []
        accepted = bool(verification.get("accepted")) and not overrides
        _stage("Verification", "Rules")
        st.markdown(
            _badge("Passed" if accepted else "Adjusted", "green" if accepted else "amber")
            + _badge(f"Final: {verification.get('final_action', '—')}", "neutral"),
            unsafe_allow_html=True,
        )
        for override in overrides:
            st.caption(f"Override · {override}")
        reasons = verification.get("reasons") or []
        for reason in reasons:
            st.caption(str(reason))

    if interrupt:
        st.divider()
        required = interrupt.get("required_role") or "reviewer"
        _stage("Approval", "Human")
        st.markdown(
            _badge(f"Pending · {str(required).title()}", "amber"),
            unsafe_allow_html=True,
        )
        st.caption("Awaiting review before the action runs.")
    elif approval:
        st.divider()
        auto = bool(approval.get("auto"))
        _stage("Approval", "Human")
        decision_text = "Auto-approved" if auto else str(approval.get("decision", "—")).title()
        st.markdown(
            _badge(decision_text, "green" if auto else "neutral")
            + _badge(str(approval.get("role", "—")).title(), "neutral"),
            unsafe_allow_html=True,
        )
        note = approval.get("note")
        if note:
            st.caption(str(note))

    if resolution:
        st.divider()
        resolution_status = str(resolution.get("status", "—"))
        _stage("Resolution")
        st.markdown(
            _badge(resolution_status, _status_kind(resolution_status))
            + _badge(str(resolution.get("action", "—")), "neutral")
            + _badge(f"Route: {resolution.get('route', '—')}", "neutral"),
            unsafe_allow_html=True,
        )
        st.write(str(resolution.get("message", "")))
        ticket_id = resolution.get("ticket_id")
        if ticket_id:
            st.caption(f"Ticket {ticket_id}")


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
    service: WorkflowService,
    selection: ModelSelection,
    demo: DemoConfig,
    review_config: ReviewConfig,
) -> None:
    with st.container(border=True):
        st.markdown("#### Request")
        outcome = st.session_state.get("current")
        if not isinstance(outcome, dict):
            st.caption("No request selected. Submit one to see its progress.")
            return
        _render_pipeline(outcome)
        if outcome.get("interrupt"):
            st.divider()
            _render_approval(selection, demo, outcome, review_config)


def _render_workbench(
    service: WorkflowService,
    selection: ModelSelection,
    demo: DemoConfig,
    review_config: ReviewConfig,
) -> None:
    left, right = st.columns([0.8, 1.5], gap="large")
    with left:
        _render_submit_card(service, selection, demo, review_config)
    with right:
        _render_pipeline_card(service, selection, demo, review_config)


def _request_label(requests_by_id: Mapping[str, Mapping[str, Any]], request_id: str) -> str:
    item = requests_by_id.get(request_id, {})
    status = str(item.get("status", "unknown")).replace("_", " ")
    summary = str(item.get("summary", ""))[:60]
    return f"{request_id} · {status} · {summary}"


def _render_verification(result: Mapping[str, Any]) -> None:
    if result.get("valid"):
        st.success(f"Chain verified · {result.get('events', 0)} events")
        return
    broken = result.get("broken_at")
    reason = result.get("reason") or "unknown reason"
    st.error(f"Chain broken at event {broken} · {reason}")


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
) -> None:
    st.markdown("#### Review real requests")
    st.caption(
        "Only explicitly reviewed cases are added to future eval runs. "
        "Requests are stored in the shared review database."
    )
    reviewer_email = _reviewer_identity(review_config)
    if reviewer_email is None:
        return

    try:
        store = ReviewStore(review_config.database_path, service.settings)
        requests = store.pending_requests()
        reviewed_cases = store.eval_cases()
    except (OSError, sqlite3.Error, ValueError) as exc:
        st.error(f"Could not open the review database: {exc}")
        return

    st.metric("Waiting for review", len(requests))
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
        with st.container(border=True):
            st.caption(
                f"{selected['submitted_at']} · {selected['provider']} / "
                f"{selected['model']} · {selected['status']}"
            )
            st.markdown("**Request**")
            st.write(selected["request_text"])
            if state.get("error"):
                st.warning(f"Model/workflow error: {state['error']}")
            st.markdown("**What the workflow produced**")
            st.json(
                {
                    "extraction": state.get("extraction"),
                    "proposal": state.get("proposal"),
                    "policy": state.get("policy"),
                    "verification": state.get("verification"),
                    "resolution": state.get("resolution"),
                }
            )

        extraction = _mapping(state.get("extraction"))
        category_values = [item.value for item in Category]
        priority_values = [item.value for item in Priority]
        initial_category = str(extraction.get("category", Category.OTHER.value))
        initial_priority = str(extraction.get("priority", Priority.MEDIUM.value))
        decision = st.radio(
            "Review outcome",
            options=["Add corrected labels to evals", "Mark reviewed; do not add"],
            key=f"review_outcome_{selected_id}",
        )
        gold: ExtractedRequest | None = None
        if decision == "Add corrected labels to evals":
            with st.form(f"review_labels_{selected_id}"):
                category = st.selectbox(
                    "Correct category",
                    category_values,
                    index=(
                        category_values.index(initial_category)
                        if initial_category in category_values
                        else category_values.index(Category.OTHER.value)
                    ),
                )
                priority = st.selectbox(
                    "Correct priority",
                    priority_values,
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
                )
                item = st.text_input(
                    "Item (optional)",
                    value=str(extraction.get("item") or ""),
                    max_chars=80,
                )
                application = st.text_input(
                    "Application (optional)",
                    value=str(extraction.get("application") or ""),
                    max_chars=80,
                )
                asset_id = st.text_input(
                    "Asset ID (optional)",
                    value=str(extraction.get("asset_id") or ""),
                    max_chars=40,
                )
                st.caption(
                    "The case uses full confidence for its expected policy label; "
                    "the model's actual confidence is still evaluated."
                )
                submitted = st.form_submit_button("Save reviewed eval case", type="primary")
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
                    store.review_request(
                        selected_id,
                        reviewer_email=reviewer_email,
                        gold=gold,
                    )
                except (ReviewError, ValidationError, sqlite3.Error, ValueError) as exc:
                    st.error(f"Could not save this review: {exc}")
                else:
                    st.success("Reviewed case saved. It will be included in future eval runs.")
                    st.rerun()
        elif st.button("Mark reviewed without adding", key=f"review_done_{selected_id}"):
            try:
                store.review_request(selected_id, reviewer_email=reviewer_email, gold=None)
            except (ReviewError, sqlite3.Error) as exc:
                st.error(f"Could not save this review: {exc}")
            else:
                st.success("Request marked as reviewed.")
                st.rerun()
    else:
        st.success("No requests are waiting for review.")

    st.divider()
    st.markdown(f"#### Reviewed eval cases · {len(reviewed_cases)}")
    if reviewed_cases:
        reviewed_jsonl = "\n".join(case.model_dump_json() for case in reviewed_cases) + "\n"
        st.download_button(
            "Download reviewed eval cases",
            data=reviewed_jsonl,
            file_name="reviewed_eval_cases.jsonl",
            mime="application/x-ndjson",
            key="download_reviewed_cases",
        )
        if st.button("Run eval suite including reviewed cases", key="run_review_evals"):
            with st.spinner("Running the eval suite..."):
                try:
                    report = service.run_evals()
                except (OSError, ValueError, sqlite3.Error) as exc:
                    st.error(f"Evaluation failed: {exc}")
                else:
                    metrics = _mapping(report.get("metrics"))
                    st.success(
                        f"Evaluated {report.get('n_cases', 0)} cases; "
                        f"{report.get('n_failures', 0)} cases have mismatches."
                    )
                    st.caption(
                        f"Extraction {_pct(metrics.get('extraction_field_accuracy'))} · "
                        f"routing {_pct(metrics.get('routing_accuracy'))} · "
                        f"P95 {metrics.get('p95_latency_ms', '—')} ms"
                    )


def _render_audit(service: WorkflowService) -> None:
    st.markdown("#### Audit log")
    st.caption("Append-only, SHA-256 hash-chained event history.")
    requests = service.list_requests(limit=30)
    requests_by_id = {
        str(item.get("request_id")): item for item in requests if item.get("request_id")
    }
    left, right = st.columns([0.9, 1.4], gap="large")
    with left, st.container(border=True):
        st.markdown("#### Requests")
        if not requests:
            st.caption("No requests recorded.")
            return
        ids = list(requests_by_id)
        current = st.session_state.get("current") or {}
        current_id = str(current.get("request_id", ""))
        default_index = ids.index(current_id) if current_id in ids else 0
        if current_id and st.session_state.get("audit_current") != current_id:
            st.session_state["audit_current"] = current_id
            st.session_state["audit_request"] = current_id
        elif st.session_state.get("audit_request") not in ids:
            st.session_state["audit_request"] = ids[default_index]
        selected = st.selectbox(
            "Request",
            options=ids,
            key="audit_request",
            format_func=lambda request_id: _request_label(requests_by_id, request_id),
        )
        if st.button("Verify integrity", key="verify_chain", width="stretch"):
            st.session_state["audit_verification"] = service.verify_audit()
        verification = st.session_state.get("audit_verification")
        if isinstance(verification, Mapping):
            _render_verification(verification)
    with right, st.container(border=True):
        st.markdown("#### Events")
        events = service.audit_for(selected)
        if not events:
            st.caption("No events recorded.")
            return
        for event in events:
            event_map = _mapping(event)
            event_type = str(event_map.get("event_type", "event"))
            label = (
                f"{event_type.replace('_', ' ')} · "
                f"{event_map.get('actor', '—')} · {event_map.get('role', '—')}"
            )
            with st.expander(label):
                hash_value = str(event_map.get("hash", ""))
                st.caption(f"{event_map.get('timestamp', '')} · hash {hash_value[:16]}…")
                st.json(event_map.get("payload") or {})


def _render_metrics(service: WorkflowService) -> None:
    st.markdown("#### Model quality")
    try:
        report = service.get_eval_report()
    except NotFoundError:
        try:
            report = json.loads(EVAL_REPORT.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            st.info(f"No eval report is available: {exc}")
            return
    except (OSError, json.JSONDecodeError) as exc:
        st.info(f"No eval report is available: {exc}")
        return
    metrics = _mapping(report.get("metrics"))
    provider = str(report.get("provider", "—"))
    model = str(report.get("model", "—"))
    engine = "Deterministic engine" if provider == "mock" else f"{provider} · {model}"
    st.caption(
        f"{report.get('n_cases', '—')} cases · "
        f"{engine} · "
        f"{report.get('n_failures', '—')} open issues"
    )

    p95 = metrics.get("p95_latency_ms")
    try:
        p95_text = f"{float(p95):.1f} ms"
    except (TypeError, ValueError):
        p95_text = "—"
    cards = [
        ("Extraction accuracy", _pct(metrics.get("extraction_field_accuracy"))),
        ("Policy accuracy", _pct(metrics.get("policy_decision_accuracy"))),
        ("Routing accuracy", _pct(metrics.get("routing_accuracy"))),
        ("P95 latency", p95_text),
        ("Cost per request", _money(metrics.get("cost_per_request_usd"))),
        ("Auto-resolution", _pct(metrics.get("auto_resolution_rate"))),
        ("Approval accuracy", _pct(metrics.get("approval_requirement_accuracy"))),
        ("Execution success", _pct(metrics.get("execution_success_rate"))),
    ]
    columns = st.columns(4)
    for index, (label, value) in enumerate(cards):
        with columns[index % 4]:
            st.metric(label, value)

    st.divider()
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("#### Field accuracy")
        for field, value in (report.get("field_accuracy") or {}).items():
            st.caption(f"{field} · {_pct(value)}")
            st.progress(_score(value))
    with right:
        st.markdown("#### By category")
        rows = []
        for category, row in (report.get("by_category") or {}).items():
            row_map = _mapping(row)
            rows.append(
                {
                    "Category": category,
                    "N": row_map.get("count", "—"),
                    "Extract": _pct(row_map.get("extraction_exact_match")),
                    "Policy": _pct(row_map.get("policy_decision_accuracy")),
                    "Route": _pct(row_map.get("routing_accuracy")),
                    "Approval": _pct(row_map.get("approval_requirement_accuracy")),
                }
            )
        st.dataframe(rows, hide_index=True)

    st.divider()
    st.markdown("#### Open issues")
    failures = report.get("failures") or []
    if not failures:
        st.success("No open issues.")
        return
    st.caption(f"{len(failures)} open issues from the baseline run.")
    for failure in failures:
        failure_map = _mapping(failure)
        failure_types = ", ".join(str(item) for item in (failure_map.get("failure_types") or []))
        with st.expander(f"{failure_map.get('case_id', 'case')} · {failure_types or 'failure'}"):
            st.write(str(failure_map.get("request_text", "")))
            st.json(
                {
                    "expected": failure_map.get("expected"),
                    "predicted": failure_map.get("predicted"),
                    "actual_policy": failure_map.get("actual_policy"),
                    "actual_action": failure_map.get("actual_action"),
                    "actual_route": failure_map.get("actual_route"),
                }
            )


def _render_permissions(service: WorkflowService) -> None:
    st.markdown("#### Access control")
    st.caption("Tool permissions by role.")
    info = service.tools_info()
    matrix = _mapping(info.get("matrix"))
    tools = {str(tool.get("name")): _mapping(tool) for tool in (info.get("tools") or [])}
    rows = []
    for name, roles in matrix.items():
        role_map = _mapping(roles)
        tool = tools.get(name, {})
        rows.append(
            {
                "Tool": name,
                "Risk": str(tool.get("risk", "—")).title(),
                "Employee": "✓" if role_map.get("employee") else "—",
                "Reviewer": "✓" if role_map.get("reviewer") else "—",
                "Admin": "✓" if role_map.get("admin") else "—",
                "System": "✓" if role_map.get("system") else "—",
            }
        )
    st.dataframe(rows, hide_index=True)
    with st.expander("Tool catalog"):
        for name, tool in tools.items():
            st.markdown(f"**`{name}`** — {tool.get('description', '')}")


def main() -> None:
    st.set_page_config(
        page_title="IT Service Desk",
        page_icon=str(REPO_ROOT / "assets" / "favicon.png"),
        layout="wide",
    )
    st.markdown(_CSS, unsafe_allow_html=True)
    server = _read_server_llm()
    demo = _read_demo_config()
    review_config = _read_review_config()
    workdir = _ensure_workdir()
    selection = _render_sidebar(server, demo)
    service = _ensure_service(workdir, selection, review_config)
    _render_header()
    _show_flash()

    requests_tab, quality_tab, review_tab, audit_tab, access_tab = st.tabs(
        ["Requests", "Quality", "Review", "Audit", "Access"]
    )
    with requests_tab:
        _render_workbench(service, selection, demo, review_config)
    with quality_tab:
        _render_metrics(service)
    with review_tab:
        _render_review_queue(service, review_config)
    with audit_tab:
        _render_audit(service)
    with access_tab:
        _render_permissions(service)


if __name__ == "__main__":
    main()
