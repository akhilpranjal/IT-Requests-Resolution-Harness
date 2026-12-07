"""Service layer: one place that owns the graph, audit log, tools and eval runs."""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import dataclass
from typing import Any

from langgraph.types import Command

from .audit import AuditLog
from .config import Settings
from .graph import (
    CheckpointHandle,
    WorkflowRuntime,
    build_checkpointer,
    build_graph,
    validate_approval,
)
from .llm import LLMProvider, build_provider
from .models import ApprovalDecision, Role
from .tools import DemoTools, ToolRegistry, build_registry


class WorkflowError(RuntimeError):
    """The request could not be started or resumed."""


class NotFoundError(WorkflowError):
    """No such request/thread."""


class ApprovalNotAllowed(WorkflowError):
    """The reviewer's role or chosen action is not permitted."""


@dataclass
class WorkflowOutcome:
    request_id: str
    status: str
    state: dict[str, Any]
    interrupt: dict[str, Any] | None = None


DEMO_SAMPLES: list[dict[str, str]] = [
    {
        "label": "Auto-resolved facilities request",
        "requester_email": "maya@northstar.example",
        "text": "My office chair is broken. Can I get a new one? No rush.",
        "why": "Low-risk facilities requests route automatically. No human interrupt.",
    },
    {
        "label": "Reviewer approval: VPN reset",
        "requester_email": "leo@northstar.example",
        "text": "My VPN keeps dropping and I can't connect. This is blocking my work.",
        "why": "A high-priority network issue pauses at the reviewer interrupt.",
    },
    {
        "label": "Admin approval: stolen laptop",
        "requester_email": "ada@northstar.example",
        "text": "My laptop was stolen at the airport. It has customer data on it.",
        "why": "Security incidents require an admin and a security escalation.",
    },
    {
        "label": "Verification override: monitor",
        "requester_email": "sam@northstar.example",
        "text": "Could I get a second monitor for my desk? No rush.",
        "why": "The model proposes laptop provisioning; policy only allows a ticket.",
    },
    {
        "label": "Low-confidence human review",
        "requester_email": "maya@northstar.example",
        "text": "I'm starting on Monday. What do I need for onboarding?",
        "why": "Low extraction confidence forces a reviewer even for a low-risk request.",
    },
]


class WorkflowService:
    def __init__(
        self,
        settings: Settings,
        *,
        provider: LLMProvider | None = None,
        checkpointer: CheckpointHandle | None = None,
        tools: DemoTools | None = None,
        audit: AuditLog | None = None,
    ):
        self.settings = settings
        settings.ensure_directories()
        self.provider = provider or build_provider(settings)
        self.audit = audit or AuditLog(settings.audit_path)
        self.tools = tools or DemoTools()
        self.registry: ToolRegistry = build_registry(self.tools)
        self.runtime = WorkflowRuntime(
            provider=self.provider,
            settings=settings,
            audit=self.audit,
            registry=self.registry,
        )
        self._checkpoint = checkpointer or build_checkpointer(settings)
        self.graph = build_graph(self.runtime, self._checkpoint.saver)
        self._lock = threading.RLock()
        self._eval_lock = threading.Lock()

    def close(self) -> None:
        close = getattr(self.provider, "close", None)
        if callable(close):
            close()
        self._checkpoint.close()

    @staticmethod
    def _config(request_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": request_id}}

    @staticmethod
    def _state_from_result(result: dict[str, Any]) -> dict[str, Any]:
        return {key: value for key, value in result.items() if key != "__interrupt__"}

    def _outcome(self, request_id: str, result: dict[str, Any]) -> WorkflowOutcome:
        state = self._state_from_result(result)
        if "__interrupt__" in result:
            interrupts = result["__interrupt__"]
            payload = interrupts[0].value if interrupts else {}
            return WorkflowOutcome(
                request_id=request_id,
                status="pending_approval",
                state=state,
                interrupt=payload,
            )
        resolution = state.get("resolution") or {}
        return WorkflowOutcome(
            request_id=request_id,
            status=str(resolution.get("status", state.get("status", "unknown"))),
            state=state,
            interrupt=None,
        )

    def submit(
        self,
        *,
        requester_email: str,
        text: str,
        role: Role = Role.EMPLOYEE,
    ) -> WorkflowOutcome:
        request_id = f"req_{uuid.uuid4().hex[:12]}"
        config = self._config(request_id)
        initial: dict[str, Any] = {
            "request_id": request_id,
            "requester_email": requester_email.strip().lower(),
            "request_text": text.strip(),
            "submitted_role": role.value,
        }
        with self._lock:
            try:
                result = self.graph.invoke(initial, config=config)
            except Exception as exc:
                self.audit.append(
                    request_id=request_id,
                    event_type="error",
                    actor="service",
                    role=Role.SYSTEM,
                    payload={"stage": "invoke", "error": f"{type(exc).__name__}: {exc}"},
                )
                raise WorkflowError(f"Workflow failed: {exc}") from exc
        return self._outcome(request_id, result)

    def get(self, request_id: str) -> WorkflowOutcome:
        config = self._config(request_id)
        with self._lock:
            snapshot = self.graph.get_state(config)
        if not snapshot.values:
            raise NotFoundError(f"Request '{request_id}' was not found.")
        if snapshot.interrupts:
            return WorkflowOutcome(
                request_id=request_id,
                status="pending_approval",
                state=dict(snapshot.values),
                interrupt=snapshot.interrupts[0].value,
            )
        values = dict(snapshot.values)
        resolution = values.get("resolution") or {}
        return WorkflowOutcome(
            request_id=request_id,
            status=str(resolution.get("status", values.get("status", "unknown"))),
            state=values,
            interrupt=None,
        )

    def resume(self, request_id: str, decision: ApprovalDecision) -> WorkflowOutcome:
        config = self._config(request_id)
        with self._lock:
            snapshot = self.graph.get_state(config)
            if not snapshot.values:
                raise NotFoundError(f"Request '{request_id}' was not found.")
            if not snapshot.interrupts:
                raise WorkflowError(f"Request '{request_id}' is not waiting for approval.")
            payload = snapshot.interrupts[0].value
            error = validate_approval(payload, decision, self.registry)
            if error:
                raise ApprovalNotAllowed(error)
            try:
                result = self.graph.invoke(
                    Command(resume=decision.model_dump(mode="json")),
                    config=config,
                )
            except Exception as exc:
                self.audit.append(
                    request_id=request_id,
                    event_type="error",
                    actor="service",
                    role=Role.SYSTEM,
                    payload={"stage": "resume", "error": f"{type(exc).__name__}: {exc}"},
                )
                raise WorkflowError(f"Resume failed: {exc}") from exc
        return self._outcome(request_id, result)

    def list_requests(self, limit: int = 50) -> list[dict[str, Any]]:
        return self.audit.list_requests(limit=limit)

    def audit_for(self, request_id: str) -> list[dict[str, Any]]:
        return self.audit.read(request_id=request_id)

    def verify_audit(self) -> dict[str, Any]:
        return self.audit.verify()

    def tools_info(self) -> dict[str, Any]:
        return {
            "tools": [info.model_dump(mode="json") for info in self.registry.infos()],
            "roles": [role.value for role in Role],
            "matrix": self.registry.matrix(),
        }

    def demo_samples(self) -> list[dict[str, str]]:
        return DEMO_SAMPLES

    def get_eval_report(self) -> dict[str, Any]:
        path = self.settings.eval_report_path
        if not path.exists():
            raise NotFoundError("No eval report has been generated yet.")
        return json.loads(path.read_text(encoding="utf-8"))

    def run_evals(
        self,
        *,
        limit: int | None = None,
        promote_failures: bool = False,
    ) -> dict[str, Any]:
        from .evals.dataset import combine_cases, load_cases
        from .evals.regressions import RegressionStore
        from .evals.runner import run_evals, sample_cases, write_report

        with self._eval_lock:
            cases = load_cases(self.settings.eval_cases_path)
            regressions = RegressionStore(self.settings.regressions_path)
            cases = combine_cases(cases, regressions.load())
            if limit is not None and limit > 0:
                cases = sample_cases(cases, limit)
            report = run_evals(cases, self.settings, provider=self.provider)
            if promote_failures:
                report["regressions_promoted"] = regressions.promote(report["failures"])
            write_report(report, self.settings.eval_report_path)
            return report
