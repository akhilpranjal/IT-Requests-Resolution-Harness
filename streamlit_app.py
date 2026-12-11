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
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import streamlit as st
from pydantic import ValidationError

from intake_resolution.config import Settings
from intake_resolution.graph import memory_checkpointer
from intake_resolution.models import EMAIL_RE, Action, ApprovalDecision, Role, role_rank
from intake_resolution.service import (
    ApprovalNotAllowed,
    NotFoundError,
    WorkflowError,
    WorkflowOutcome,
    WorkflowService,
)

REPO_ROOT = Path(__file__).resolve().parent
EVAL_REPORT = REPO_ROOT / "data" / "eval_report.json"
MOCK_LABEL = "Mock (deterministic, free)"
OPENAI_LABEL = "OpenAI-compatible API"
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_BASE_URL = "https://api.openai.com/v1"
SHARED_KEY_DEFAULT_LIMIT = 10
SHARED_KEY_DEFAULT_MAX_CHARS = 1200
REAL_MODEL_MAX_CHARS = 4000
SESSION_REQUEST_LIMIT = 50

_CSS = """
<style>
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1250px; }
.ir-badge {
  display: inline-flex; align-items: center; border-radius: 999px;
  padding: 2px 9px; margin: 0 4px 4px 0; font-size: .72rem; font-weight: 700;
  border: 1px solid transparent; white-space: nowrap;
}
.ir-neutral { background:#f3f4f6; color:#374151; border-color:#e5e7eb; }
.ir-blue { background:#eff6ff; color:#1d4ed8; border-color:#bfdbfe; }
.ir-green { background:#ecfdf5; color:#047857; border-color:#a7f3d0; }
.ir-amber { background:#fffbeb; color:#b45309; border-color:#fde68a; }
.ir-red { background:#fef2f2; color:#dc2626; border-color:#fecaca; }
.ir-purple { background:#f5f3ff; color:#7c3aed; border-color:#ddd6fe; }
.ir-coral { background:#fff1f2; color:#be123c; border-color:#fecdd3; }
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


def _read_server_llm() -> ServerLLM:
    """Resolve an optional shared key from Streamlit secrets or the environment."""
    data = _secret_data()
    llm = _mapping(data.get("llm"))
    api_key = _first(
        llm.get("api_key"),
        llm.get("llm_api_key"),
        llm.get("OPENAI_API_KEY"),
        data.get("OPENAI_API_KEY"),
        data.get("LLM_API_KEY"),
        os.getenv("OPENAI_API_KEY"),
        os.getenv("LLM_API_KEY"),
    )
    model = _first(
        llm.get("model"),
        llm.get("llm_model"),
        data.get("LLM_MODEL"),
        os.getenv("LLM_MODEL"),
    )
    base_url = _first(
        llm.get("base_url"),
        llm.get("llm_base_url"),
        data.get("LLM_BASE_URL"),
        os.getenv("LLM_BASE_URL"),
    )
    return ServerLLM(
        api_key=api_key,
        model=model or DEFAULT_MODEL,
        base_url=(base_url or DEFAULT_BASE_URL).rstrip("/"),
    )


def _ensure_workdir() -> Path:
    workdir = st.session_state.get("workdir")
    if not isinstance(workdir, Path):
        workdir = Path(tempfile.mkdtemp(prefix="intake-streamlit-"))
        st.session_state["workdir"] = workdir
    return workdir


def _build_settings(workdir: Path, selection: ModelSelection) -> Settings:
    return Settings(
        data_dir=workdir,
        audit_path=workdir / "audit.jsonl",
        checkpoint_path=Path(":memory:"),
        eval_cases_path=REPO_ROOT / "data" / "eval_cases.jsonl",
        regressions_path=workdir / "regressions.jsonl",
        eval_report_path=EVAL_REPORT,
        llm_provider=selection.provider,
        llm_model=selection.model,
        llm_base_url=selection.base_url or DEFAULT_BASE_URL,
        llm_api_key=selection.api_key,
        llm_timeout_s=25.0 if selection.shared else 30.0,
        max_llm_retries=0 if selection.shared else 1,
        request_max_chars=selection.max_chars,
    )


def _fingerprint(selection: ModelSelection) -> str:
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
        },
        sort_keys=True,
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _ensure_service(workdir: Path, selection: ModelSelection) -> WorkflowService:
    fingerprint = _fingerprint(selection)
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
        _build_settings(workdir, selection),
        checkpointer=memory_checkpointer(),
    )
    st.session_state["service"] = service
    st.session_state["service_fingerprint"] = fingerprint
    st.session_state["current"] = None
    st.session_state.pop("audit_verification", None)
    if had_current:
        _set_flash("info", "Model settings changed; the workbench was reset.")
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
        "pending_approval": "purple",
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
    st.sidebar.header("Model")
    st.sidebar.caption("Mock is free and deterministic. A real model is optional.")
    source = st.sidebar.radio(
        "Provider",
        options=[MOCK_LABEL, OPENAI_LABEL],
        key="model_source",
        help=(
            "The mock provider needs no API key and powers the committed eval "
            "baseline. The OpenAI-compatible option uses a real model for extraction "
            "and proposal."
        ),
    )
    st.session_state.setdefault("model_name", server.model)
    st.session_state.setdefault("base_url", server.base_url)

    visitor_key = ""
    use_server = False
    if source == OPENAI_LABEL:
        visitor_key = st.sidebar.text_input(
            "Your API key",
            type="password",
            key="visitor_api_key",
            help="Used only for this browser session. It is never written to the repo.",
        )
        model = st.sidebar.text_input("Model", key="model_name")
        base_url = st.sidebar.text_input("Base URL", key="base_url")
        if server.has_key:
            use_server = st.sidebar.checkbox(
                "Use the demo's shared key",
                key="use_server_key",
                help=(
                    f"Limited to {demo.shared_key_session_limit} real-model requests "
                    f"per browser session and {demo.shared_key_max_chars} characters "
                    "per request."
                ),
            )
            used = int(st.session_state.get("shared_calls", 0))
            st.sidebar.caption(f"Shared key usage: {used}/{demo.shared_key_session_limit}")
        else:
            st.sidebar.caption("No shared server key is configured. Paste your own key.")
        if not visitor_key.strip() and not use_server:
            st.sidebar.warning("No key yet; the app will use the mock provider.")
    else:
        model = "heuristic-v1"
        base_url = ""
        st.sidebar.caption("No API key needed.")
        if server.has_key:
            st.sidebar.caption(
                "A shared real-model key is configured. Switch to OpenAI-compatible to try it."
            )

    st.sidebar.divider()
    st.sidebar.subheader("Acting as")
    st.sidebar.selectbox(
        "Role",
        options=["employee", "reviewer", "admin"],
        key="acting_role",
        format_func=lambda value: value.title(),
        on_change=_sync_reviewer,
        help="Approvals require reviewer or admin. The backend checks the role again.",
    )
    st.sidebar.divider()
    st.sidebar.caption(
        "Source: [GitHub](https://github.com/akhilpranjal/IT-Requests-Resolution-Harness)"
    )

    return _resolve_model(server, demo, source, visitor_key, model, base_url, use_server)


def _resolve_model(
    server: ServerLLM,
    demo: DemoConfig,
    source: str,
    visitor_key: str,
    model: str,
    base_url: str,
    use_server: bool,
) -> ModelSelection:
    key = visitor_key.strip()
    if source == MOCK_LABEL:
        return ModelSelection("mock", "heuristic-v1", "", "", "mock", False, REAL_MODEL_MAX_CHARS)
    if key:
        return ModelSelection(
            "openai",
            model.strip() or server.model,
            (base_url.strip() or server.base_url).rstrip("/"),
            key,
            "your key",
            False,
            REAL_MODEL_MAX_CHARS,
        )
    if use_server and server.has_key:
        return ModelSelection(
            "openai",
            model.strip() or server.model,
            (base_url.strip() or server.base_url).rstrip("/"),
            server.api_key,
            "shared demo key",
            True,
            demo.shared_key_max_chars,
        )
    return ModelSelection(
        "mock", "heuristic-v1", "", "", "mock (no key)", False, REAL_MODEL_MAX_CHARS
    )


def _render_header(selection: ModelSelection, demo: DemoConfig) -> None:
    st.title("Intake to Resolution")
    st.caption(
        "A verified, human-in-the-loop agent workflow. The model extracts facts and "
        "proposes an action; code enforces policy, permissions, approvals, audit and evals."
    )
    provider_kind = "blue" if selection.provider == "openai" else "neutral"
    source_kind = "purple" if selection.shared else "neutral"
    model_badge = _badge(f"{selection.provider} · {selection.model}", provider_kind)
    source_badge = _badge(f"source: {selection.source}", source_kind)
    isolation_badge = _badge("session-isolated audit", "green")
    st.markdown(
        " ".join([model_badge, source_badge, isolation_badge]),
        unsafe_allow_html=True,
    )

    if selection.shared:
        used = int(st.session_state.get("shared_calls", 0))
        if used >= demo.shared_key_session_limit:
            st.warning(
                "The shared demo key has reached its per-session limit. Paste your own "
                "key in the sidebar or switch to the mock provider."
            )
        else:
            st.info(
                f"Shared key: {used}/{demo.shared_key_session_limit} requests used in "
                "this session. Requests are shorter and retries are disabled to control cost."
            )
    elif selection.source == "mock (no key)":
        st.info("No API key was provided, so the app is using the deterministic mock provider.")


def _apply_sample(sample: dict[str, str]) -> None:
    st.session_state["intake_email"] = sample["requester_email"]
    st.session_state["intake_text"] = sample["text"]
    st.session_state["sample_why"] = sample.get("why", "")
    st.session_state["current"] = None
    _reset_approval_state()


def _submit_request(selection: ModelSelection, demo: DemoConfig) -> None:
    service = st.session_state.get("service")
    if not isinstance(service, WorkflowService):
        _set_flash("error", "The workflow service is not ready yet.")
        return
    email = str(st.session_state.get("intake_email", "")).strip().lower()
    text = str(st.session_state.get("intake_text", "")).strip()
    if not EMAIL_RE.fullmatch(email):
        _set_flash("error", "Enter a valid requester email.")
        return
    if not text:
        _set_flash("error", "Enter a request.")
        return
    submitted = int(st.session_state.get("session_requests", 0))
    if submitted >= SESSION_REQUEST_LIMIT:
        _set_flash(
            "warning",
            "This demo session has reached its request limit. Refresh the page to "
            "start a new session.",
        )
        return
    if selection.shared:
        used = int(st.session_state.get("shared_calls", 0))
        if used >= demo.shared_key_session_limit:
            _set_flash(
                "error",
                "The shared demo key has reached its per-session limit. Add your own "
                "key or switch to mock.",
            )
            return
    try:
        outcome = service.submit(
            requester_email=email,
            text=text,
            role=Role(str(st.session_state.get("acting_role", "employee"))),
        )
    except (WorkflowError, ValidationError, ValueError) as exc:
        _set_flash("error", f"Could not run the workflow: {exc}")
        return
    st.session_state["current"] = _outcome_dict(outcome)
    st.session_state["sample_why"] = ""
    st.session_state["session_requests"] = int(st.session_state.get("session_requests", 0)) + 1
    if selection.shared:
        st.session_state["shared_calls"] = int(st.session_state.get("shared_calls", 0)) + 1
    _reset_approval_state()
    _set_flash("success", f"Workflow {outcome.status.replace('_', ' ')}.")


def _resume_request(selection: ModelSelection) -> None:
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
    st.session_state["current"] = _outcome_dict(outcome)
    _reset_approval_state()
    _set_flash("success", f"Decision submitted: {outcome.status.replace('_', ' ')}.")


def _render_submit_card(
    service: WorkflowService, selection: ModelSelection, demo: DemoConfig
) -> None:
    with st.container(border=True):
        st.markdown("### Submit an intake request")
        st.caption("Pick a sample or write your own. The authenticated email is authoritative.")
        st.session_state.setdefault("intake_email", "maya@northstar.example")
        st.session_state.setdefault(
            "intake_text",
            "My office chair is broken. Can I get a new one? No rush.",
        )
        st.text_input("Requester email", key="intake_email")
        st.text_area("Request", key="intake_text", height=140)
        st.button(
            "Run workflow",
            type="primary",
            key="submit_request",
            width="stretch",
            on_click=_submit_request,
            args=(selection, demo),
        )
        st.divider()
        st.markdown("**Samples**")
        for index, sample in enumerate(service.demo_samples()):
            st.button(
                sample["label"],
                key=f"sample_{index}",
                help=sample["text"],
                width="stretch",
                on_click=_apply_sample,
                args=(sample,),
            )
        why = st.session_state.get("sample_why")
        if why:
            st.caption(why)
        st.divider()
        st.markdown("**What the harness guarantees**")
        st.markdown(
            "- **Verification:** the proposed action must be in the policy's allowed set.\n"
            "- **Permissions:** tools check the role that approved the action.\n"
            "- **Approval:** a LangGraph interrupt pauses for reviewer/admin decisions.\n"
            "- **Audit:** every step is hash-chained and verifiable.\n"
            "- **Evals:** failures can become permanent regression cases."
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
        f"**`{html.escape(request_id)}`** "
        + _badge(status.replace("_", " "), _status_kind(status)),
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown("**1 · Intake**")
        st.write(f"Requester: `{requester}`")
        if request_text:
            preview = request_text[:300] + ("…" if len(request_text) > 300 else "")
            st.caption(preview)

    if extraction:
        with st.container(border=True):
            category = str(extraction.get("category", "—"))
            priority = str(extraction.get("priority", "—"))
            confidence = extraction.get("confidence")
            st.markdown(
                "**2 · Extraction (model)** "
                + _badge(category, "blue")
                + _badge(f"{priority} priority", _risk_kind(priority))
                + _badge(f"confidence {_pct(confidence)}", "neutral"),
                unsafe_allow_html=True,
            )
            columns = st.columns(3)
            columns[0].metric("Item", extraction.get("item") or "—")
            columns[1].metric("Application", extraction.get("application") or "—")
            columns[2].metric("Asset", extraction.get("asset_id") or "—")
            st.caption(str(extraction.get("summary", "")))
            if _score(confidence) == 0.0:
                st.warning(
                    "The model call fell back to a safe extraction. Check the API key "
                    "or provider settings."
                )

    if policy:
        with st.container(border=True):
            approver = policy.get("approver_role")
            risk = str(policy.get("risk", "—"))
            st.markdown(
                "**3 · Policy (code)** "
                + _badge(f"route {policy.get('route', '—')}", "blue")
                + _badge(f"risk {risk}", _risk_kind(risk))
                + _badge(
                    f"approver {approver}" if approver else "auto-approved",
                    "purple" if approver else "green",
                ),
                unsafe_allow_html=True,
            )
            allowed = policy.get("allowed_actions") or []
            if allowed:
                st.caption("Allowed actions")
                st.markdown(
                    " ".join(_badge(str(action), "neutral") for action in allowed),
                    unsafe_allow_html=True,
                )
            reasons = policy.get("reasons") or []
            if reasons:
                st.caption(" ".join(str(reason) for reason in reasons))

    if proposal:
        with st.container(border=True):
            st.markdown(
                "**4 · Proposal (model)** "
                + _badge(str(proposal.get("action", "—")), "blue")
                + _badge(f"confidence {_pct(proposal.get('confidence'))}", "neutral"),
                unsafe_allow_html=True,
            )
            st.write(str(proposal.get("rationale", "")))

    if verification:
        overrides = verification.get("overrides") or []
        accepted = bool(verification.get("accepted")) and not overrides
        with st.container(border=True):
            st.markdown(
                "**5 · Verification (code)** "
                + _badge(
                    "proposal accepted" if accepted else "policy override",
                    "green" if accepted else "amber",
                )
                + _badge(f"final {verification.get('final_action', '—')}", "blue"),
                unsafe_allow_html=True,
            )
            for override in overrides:
                st.warning(str(override))
            reasons = verification.get("reasons") or []
            if reasons:
                st.caption(" ".join(str(reason) for reason in reasons))

    if interrupt:
        with st.container(border=True):
            required = interrupt.get("required_role") or "reviewer"
            st.markdown(
                "**6 · Approval (human)** " + _badge(f"requires {required}", "purple"),
                unsafe_allow_html=True,
            )
            st.caption(str(interrupt.get("instructions", "")))
    elif approval:
        with st.container(border=True):
            auto = bool(approval.get("auto"))
            st.markdown(
                "**6 · Approval (human)** "
                + _badge(
                    "auto-approved by policy" if auto else str(approval.get("decision", "—")),
                    "green" if auto else "purple",
                )
                + _badge(str(approval.get("role", "—")), "neutral"),
                unsafe_allow_html=True,
            )
            note = approval.get("note")
            if note:
                st.caption(str(note))

    if resolution:
        with st.container(border=True):
            resolution_status = str(resolution.get("status", "—"))
            st.markdown(
                "**7 · Execution + resolution** "
                + _badge(resolution_status, _status_kind(resolution_status))
                + _badge(str(resolution.get("action", "—")), "blue")
                + _badge(f"route {resolution.get('route', '—')}", "neutral"),
                unsafe_allow_html=True,
            )
            st.write(str(resolution.get("message", "")))
            ticket_id = resolution.get("ticket_id")
            if ticket_id:
                st.caption(f"Ticket: `{ticket_id}`")


def _render_approval(selection: ModelSelection, demo: DemoConfig, outcome: dict[str, Any]) -> None:
    payload = _mapping(outcome.get("interrupt"))
    required_raw = str(payload.get("required_role") or "reviewer")
    acting_raw = str(st.session_state.get("acting_role", "employee"))
    acting = Role(acting_raw) if acting_raw in {item.value for item in Role} else Role.EMPLOYEE
    required = (
        Role(required_raw) if required_raw in {item.value for item in Role} else Role.REVIEWER
    )
    can_approve = acting in {Role.REVIEWER, Role.ADMIN} and role_rank(acting) >= role_rank(required)

    with st.container(border=True):
        st.markdown(
            "### Human approval required "
            + _badge(f"policy requires {required_raw}", "purple")
            + _badge(f"you are {acting.value}", "green" if can_approve else "amber"),
            unsafe_allow_html=True,
        )
        if not can_approve:
            st.warning(
                f"Switch the sidebar role to **{required.value.title()}** to approve this request."
            )
        decision = st.radio(
            "Decision",
            options=["approve", "edit", "reject"],
            horizontal=True,
            key="approval_decision",
            disabled=not can_approve,
        )
        if decision == "edit":
            allowed = [str(item) for item in (payload.get("allowed_actions") or [])]
            if allowed:
                if st.session_state.get("approval_action") not in allowed:
                    st.session_state["approval_action"] = payload.get("final_action") or allowed[0]
                st.selectbox(
                    "Allowed action",
                    options=allowed,
                    key="approval_action",
                    disabled=not can_approve,
                )
        st.session_state.setdefault("approval_reviewer", acting.value)
        st.text_input(
            "Reviewer name",
            key="approval_reviewer",
            max_chars=120,
            disabled=not can_approve,
        )
        st.text_input(
            "Note (optional)",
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
            args=(selection,),
        )
        if selection.shared:
            used = int(st.session_state.get("shared_calls", 0))
            if used >= demo.shared_key_session_limit:
                st.caption(
                    "Shared-key limit reached. This approval still uses the checkpointed "
                    "proposal and does not call the model."
                )


def _render_pipeline_card(
    service: WorkflowService, selection: ModelSelection, demo: DemoConfig
) -> None:
    with st.container(border=True):
        st.markdown("### Workflow run")
        outcome = st.session_state.get("current")
        if not isinstance(outcome, dict):
            st.caption("Submit a request to see each checkpoint.")
            st.info(
                "No run yet. The pipeline will show extraction, policy, verification, "
                "approval and the final resolution."
            )
            return
        _render_pipeline(outcome)
        if outcome.get("interrupt"):
            st.divider()
            _render_approval(selection, demo, outcome)


def _render_workbench(
    service: WorkflowService, selection: ModelSelection, demo: DemoConfig
) -> None:
    st.subheader("Workbench")
    st.caption("Intake → Extract → Policy → Propose → Verify → Approve → Execute")
    left, right = st.columns([0.85, 1.4], gap="large")
    with left:
        _render_submit_card(service, selection, demo)
    with right:
        _render_pipeline_card(service, selection, demo)


def _request_label(requests_by_id: Mapping[str, Mapping[str, Any]], request_id: str) -> str:
    item = requests_by_id.get(request_id, {})
    status = str(item.get("status", "unknown")).replace("_", " ")
    summary = str(item.get("summary", ""))[:60]
    return f"{request_id} · {status} · {summary}"


def _render_verification(result: Mapping[str, Any]) -> None:
    if result.get("valid"):
        st.success(f"Hash chain valid · {result.get('events', 0)} events")
        return
    broken = result.get("broken_at")
    reason = result.get("reason") or "unknown reason"
    st.error(f"Hash chain broken at event {broken} · {reason}")


def _render_audit(service: WorkflowService) -> None:
    st.subheader("Audit trail")
    st.caption("Every run is appended to a session-local hash-chained audit log.")
    requests = service.list_requests(limit=30)
    requests_by_id = {
        str(item.get("request_id")): item for item in requests if item.get("request_id")
    }
    left, right = st.columns([0.9, 1.4], gap="large")
    with left, st.container(border=True):
        st.markdown("### Recent requests")
        if not requests:
            st.info("No requests yet. Submit one from the Workbench.")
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
        if st.button("Verify hash chain", key="verify_chain", width="stretch"):
            st.session_state["audit_verification"] = service.verify_audit()
        verification = st.session_state.get("audit_verification")
        if isinstance(verification, Mapping):
            _render_verification(verification)
    with right, st.container(border=True):
        st.markdown("### Event timeline")
        events = service.audit_for(selected)
        if not events:
            st.info("No events for this request.")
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
    st.subheader("Eval report")
    try:
        report = service.get_eval_report()
    except (NotFoundError, OSError, json.JSONDecodeError) as exc:
        st.info(f"No eval report is available: {exc}")
        return
    metrics = _mapping(report.get("metrics"))
    st.caption(
        f"{report.get('n_cases', '—')} cases · "
        f"{report.get('provider', '—')}/{report.get('model', '—')} · "
        f"{report.get('generated_at', '—')} · {report.get('n_failures', '—')} failures"
    )

    p95 = metrics.get("p95_latency_ms")
    try:
        p95_text = f"{float(p95):.1f} ms"
    except (TypeError, ValueError):
        p95_text = "—"
    cards = [
        (
            "Extraction accuracy",
            _pct(metrics.get("extraction_field_accuracy")),
            "structured fields",
        ),
        ("Policy accuracy", _pct(metrics.get("policy_decision_accuracy")), "action + route"),
        ("Routing accuracy", _pct(metrics.get("routing_accuracy")), "final queue"),
        ("P95 latency", p95_text, "end-to-end"),
        ("Cost / request", _money(metrics.get("cost_per_request_usd")), "estimated for mock"),
        ("Auto-resolution", _pct(metrics.get("auto_resolution_rate")), "no human needed"),
        (
            "Approval gate",
            _pct(metrics.get("approval_requirement_accuracy")),
            "matches gold policy",
        ),
        ("Execution success", _pct(metrics.get("execution_success_rate")), "no tool errors"),
    ]
    columns = st.columns(4)
    for index, (label, value, help_text) in enumerate(cards):
        with columns[index % 4]:
            st.metric(label, value)
            st.caption(help_text)

    st.divider()
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("#### Field accuracy")
        for field, value in (report.get("field_accuracy") or {}).items():
            st.caption(f"{field} · {_pct(value)}")
            st.progress(_score(value))
        st.caption(
            f"Summary overlap: {_pct(metrics.get('summary_overlap'))} · "
            f"Policy engine sanity: {_pct(metrics.get('policy_engine_sanity'))}"
        )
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
    st.markdown("#### Failures become regression cases")
    st.caption(
        "This Streamlit app shows the committed report read-only. Promote failures "
        "from the CLI with `intake evals --promote-failures`."
    )
    failures = report.get("failures") or []
    if not failures:
        st.success("No failures in this run.")
        return
    st.warning(f"{len(failures)} failures in this baseline.")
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
    st.subheader("Role and tool permissions")
    st.caption(
        "The model never executes tools. The workflow calls "
        "ToolRegistry.execute(role, tool, args), and the registry rejects any role "
        "that is not explicitly allowed."
    )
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
                "Risk": tool.get("risk", "—"),
                "Employee": "✓" if role_map.get("employee") else "—",
                "Reviewer": "✓" if role_map.get("reviewer") else "—",
                "Admin": "✓" if role_map.get("admin") else "—",
                "System": "✓" if role_map.get("system") else "—",
            }
        )
    st.dataframe(rows, hide_index=True)
    with st.expander("Tool descriptions"):
        for name, tool in tools.items():
            st.markdown(f"**`{name}`** — {tool.get('description', '')}")


def main() -> None:
    st.set_page_config(
        page_title="Intake to Resolution",
        page_icon="🛠️",
        layout="wide",
    )
    st.markdown(_CSS, unsafe_allow_html=True)
    server = _read_server_llm()
    demo = _read_demo_config()
    workdir = _ensure_workdir()
    selection = _render_sidebar(server, demo)
    service = _ensure_service(workdir, selection)
    _render_header(selection, demo)
    _show_flash()

    workbench, metrics, audit, permissions = st.tabs(
        ["Workbench", "Metrics", "Audit", "Permissions"]
    )
    with workbench:
        _render_workbench(service, selection, demo)
    with metrics:
        _render_metrics(service)
    with audit:
        _render_audit(service)
    with permissions:
        _render_permissions(service)


if __name__ == "__main__":
    main()
