"""The LangGraph workflow.

    receive -> extract -> policy -> propose -> verify -> approval -> execute

The model is used only in ``extract`` and ``propose``. Everything that matters for
control (policy, verification, permissions, approval, audit) is deterministic code.
"""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import ValidationError

from .audit import AuditLog
from .config import Settings
from .llm import LLMError, LLMProvider, LLMResult, parse_json_object
from .models import (
    Action,
    ApprovalDecision,
    ApprovalResult,
    Category,
    ExtractedRequest,
    LLMCall,
    ModelProposal,
    PolicyDecision,
    Priority,
    Resolution,
    Role,
    VerificationResult,
    role_rank,
)
from .policy import decide_policy
from .tools import ToolRegistry

ACTION_TOOL: dict[Action, str] = {
    Action.RESET_VPN: "reset_vpn_session",
    Action.RESET_PASSWORD: "reset_password",
    Action.PROVISION_LAPTOP: "provision_laptop",
    Action.GRANT_ACCESS: "grant_application_access",
    Action.ESCALATE_SECURITY: "escalate_to_security",
    Action.CREATE_TICKET: "create_ticket",
    Action.ROUTE_TO_TEAM: "route_to_team",
}


class WorkflowState(TypedDict, total=False):
    request_id: str
    requester_email: str
    request_text: str
    submitted_role: str
    extraction: dict[str, Any]
    proposal: dict[str, Any]
    policy: dict[str, Any]
    verification: dict[str, Any]
    approval: dict[str, Any] | None
    tool_calls: list[dict[str, Any]]
    llm_calls: list[dict[str, Any]]
    resolution: dict[str, Any] | None
    status: str
    error: str | None


@dataclass
class WorkflowRuntime:
    provider: LLMProvider
    settings: Settings
    audit: AuditLog
    registry: ToolRegistry


@dataclass
class CheckpointHandle:
    saver: Any
    close: Callable[[], None] = lambda: None


def build_checkpointer(settings: Settings) -> CheckpointHandle:
    """Use durable SQLite checkpoints in the app, memory checkpoints in tests/evals."""
    if str(settings.checkpoint_path) == ":memory:":
        from langgraph.checkpoint.memory import MemorySaver

        return CheckpointHandle(saver=MemorySaver())

    from langgraph.checkpoint.sqlite import SqliteSaver

    settings.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(settings.checkpoint_path), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return CheckpointHandle(saver=saver, close=conn.close)


def memory_checkpointer() -> CheckpointHandle:
    from langgraph.checkpoint.memory import MemorySaver

    return CheckpointHandle(saver=MemorySaver())


def _new_request_id() -> str:
    return f"req_{uuid.uuid4().hex[:12]}"


def _llm_call(result: LLMResult, stage: str) -> dict[str, Any]:
    return LLMCall(
        provider=result.provider,
        model=result.model,
        stage=stage,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        cost_usd=result.cost_usd,
        latency_ms=result.latency_ms,
        cost_is_estimate=result.cost_is_estimate,
    ).model_dump(mode="json")


def _summary(text: str, limit: int = 200) -> str:
    normalized = " ".join(text.split())
    return normalized[:limit] if normalized else "No request text"


def verify_proposal(
    *,
    proposal: ModelProposal,
    policy: PolicyDecision,
    extraction: ExtractedRequest,
    registry: ToolRegistry,
) -> VerificationResult:
    """Code-level verification of the model's proposed action."""
    overrides: list[str] = []
    reasons: list[str] = []
    action = proposal.action

    if action not in policy.allowed_actions:
        overrides.append(
            f"Proposed action '{action.value}' is not allowed by policy; "
            f"using '{policy.default_action.value}'."
        )
        action = policy.default_action

    if action is Action.GRANT_ACCESS and not extraction.application:
        overrides.append("Grant access requires a named application; using a ticket.")
        action = Action.CREATE_TICKET

    if action is Action.PROVISION_LAPTOP and extraction.item != "laptop":
        overrides.append("Laptop provisioning requires a laptop item; using a ticket.")
        action = Action.CREATE_TICKET

    required_role = policy.approver_role or Role.SYSTEM
    tool = registry.get(ACTION_TOOL[action])
    if tool is not None and required_role not in tool.allowed_roles:
        overrides.append(
            f"Role '{required_role.value}' cannot execute '{tool.name}'; using a ticket."
        )
        action = Action.CREATE_TICKET

    requires_human = policy.requires_human
    approver = policy.approver_role
    if proposal.confidence < 0.5 and not requires_human:
        requires_human = True
        approver = Role.REVIEWER
        reasons.append("Proposal confidence is low; a reviewer must confirm the action.")
    if proposal.confidence < 0.5 and requires_human and approver is None:
        approver = Role.REVIEWER

    return VerificationResult(
        accepted=not overrides,
        proposed_action=proposal.action,
        final_action=action,
        overrides=overrides,
        requires_human=requires_human,
        approver_role=approver,
        reasons=reasons,
    )


def build_approval_payload(
    state: WorkflowState, verification: VerificationResult
) -> dict[str, Any]:
    policy = PolicyDecision.model_validate(state["policy"])
    return {
        "request_id": state["request_id"],
        "requester": state["requester_email"],
        "request_text": state["request_text"],
        "extraction": state["extraction"],
        "policy": state["policy"],
        "proposal": state["proposal"],
        "verification": verification.model_dump(mode="json"),
        "allowed_actions": [action.value for action in policy.allowed_actions],
        "required_role": verification.approver_role.value if verification.approver_role else None,
        "risk": policy.risk.value,
        "route": policy.route,
        "final_action": verification.final_action.value,
        "instructions": (
            "Approve, edit to another allowed action, or reject. Your role must be "
            "allowed to execute the selected action."
        ),
    }


def validate_approval(
    payload: dict[str, Any],
    decision: ApprovalDecision,
    registry: ToolRegistry,
) -> str | None:
    """Return an error message if this approval is not permitted."""
    if decision.role not in {Role.REVIEWER, Role.ADMIN}:
        return "Only a reviewer or admin can approve a request."

    required_raw = payload.get("required_role")
    if required_raw:
        required = Role(required_raw)
        if role_rank(decision.role) < role_rank(required):
            return f"Role '{decision.role.value}' cannot approve a request that requires '{required.value}'."

    if decision.decision == "edit":
        if decision.action is None:
            return "An edited approval must include an action."
        allowed = {Action(value) for value in payload.get("allowed_actions", [])}
        if decision.action not in allowed:
            return f"Action '{decision.action.value}' is not allowed for this request."
        tool = registry.get(ACTION_TOOL[decision.action])
        if tool is not None and decision.role not in tool.allowed_roles:
            return f"Role '{decision.role.value}' cannot execute '{tool.name}'."

    if decision.decision == "approve":
        final_raw = payload.get("verification", {}).get("final_action")
        if final_raw:
            tool = registry.get(ACTION_TOOL[Action(final_raw)])
            if tool is not None and decision.role not in tool.allowed_roles:
                return f"Role '{decision.role.value}' cannot execute '{tool.name}'."

    return None


def build_tool_args(
    action: Action,
    *,
    extraction: ExtractedRequest,
    policy: PolicyDecision,
    approval: ApprovalResult,
    request_id: str,
    note: str | None = None,
) -> dict[str, Any]:
    base = {"email": extraction.requester, "request_id": request_id}
    if action is Action.RESET_VPN:
        return {**base, "reason": extraction.summary}
    if action is Action.RESET_PASSWORD:
        return base
    if action is Action.PROVISION_LAPTOP:
        return {
            **base,
            "item": extraction.item or "laptop",
            "asset_id": extraction.asset_id,
        }
    if action is Action.GRANT_ACCESS:
        return {**base, "application": extraction.application}
    if action is Action.ESCALATE_SECURITY:
        return {
            **base,
            "summary": extraction.summary,
            "priority": extraction.priority.value,
            "category": extraction.category.value,
        }
    if action is Action.ROUTE_TO_TEAM:
        return {
            **base,
            "team": policy.route,
            "summary": extraction.summary,
            "priority": extraction.priority.value,
        }
    return {
        **base,
        "summary": extraction.summary,
        "category": extraction.category.value,
        "priority": extraction.priority.value,
        "route": policy.route,
        "note": note or approval.note,
    }


class WorkflowNodes:
    def __init__(self, runtime: WorkflowRuntime):
        self.runtime = runtime

    def _audit(
        self,
        state: WorkflowState,
        event_type: str,
        *,
        actor: str,
        role: Role,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        return self.runtime.audit.append(
            request_id=state["request_id"],
            event_type=event_type,
            actor=actor,
            role=role,
            payload=payload,
        )

    def receive(self, state: WorkflowState) -> dict[str, Any]:
        request_id = state.get("request_id") or _new_request_id()
        requester = state["requester_email"].strip().lower()
        text = state["request_text"].strip()
        truncated = len(text) > self.runtime.settings.request_max_chars
        if truncated:
            text = text[: self.runtime.settings.request_max_chars]
        role = state.get("submitted_role", Role.EMPLOYEE.value)
        try:
            submitted_role = Role(role)
        except ValueError:
            submitted_role = Role.EMPLOYEE
        self._audit(
            {**state, "request_id": request_id},
            "request_received",
            actor=requester,
            role=submitted_role,
            payload={
                "requester": requester,
                "text": text,
                "summary": _summary(text, 140),
                "submitted_role": submitted_role.value,
                "truncated": truncated,
            },
        )
        return {
            "request_id": request_id,
            "requester_email": requester,
            "request_text": text,
            "submitted_role": submitted_role.value,
            "llm_calls": [],
            "tool_calls": [],
            "status": "received",
            "error": None,
        }

    def extract(self, state: WorkflowState) -> dict[str, Any]:
        calls = list(state.get("llm_calls", []))
        extraction: ExtractedRequest | None = None
        raw_text: str | None = None
        last_error: str | None = None
        identity_override = False
        attempts = 0

        for _ in range(1 + self.runtime.settings.max_llm_retries):
            attempts += 1
            try:
                result = self.runtime.provider.extract(
                    request_text=state["request_text"],
                    requester_email=state["requester_email"],
                )
                calls.append(_llm_call(result, "extract"))
                raw_text = result.text
                data = parse_json_object(result.text)
                extraction = ExtractedRequest.model_validate(data)
                # The authenticated channel is authoritative for identity.
                identity_override = extraction.requester != state["requester_email"]
                if identity_override:
                    extraction = extraction.model_copy(
                        update={"requester": state["requester_email"]}
                    )
                last_error = None
                break
            except (LLMError, ValidationError, ValueError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"

        fallback = extraction is None
        if extraction is None:
            extraction = ExtractedRequest(
                requester=state["requester_email"],
                category=Category.OTHER,
                priority=Priority.MEDIUM,
                summary=_summary(state["request_text"]),
                confidence=0.0,
            )
            self._audit(
                state,
                "error",
                actor="model",
                role=Role.SYSTEM,
                payload={"stage": "extract", "error": last_error},
            )

        self._audit(
            state,
            "extraction_completed",
            actor="model",
            role=Role.SYSTEM,
            payload={
                "extraction": extraction.model_dump(mode="json"),
                "raw": raw_text,
                "fallback": fallback,
                "attempts": attempts,
                "identity_override": identity_override,
                "error": last_error,
                "llm_call": calls[-1] if calls else None,
            },
        )
        return {
            "extraction": extraction.model_dump(mode="json"),
            "llm_calls": calls,
            "status": "extracted",
            "error": last_error,
        }

    def policy(self, state: WorkflowState) -> dict[str, Any]:
        extraction = ExtractedRequest.model_validate(state["extraction"])
        decision = decide_policy(extraction, self.runtime.settings)
        self._audit(
            state,
            "policy_decided",
            actor="policy",
            role=Role.SYSTEM,
            payload={"policy": decision.model_dump(mode="json")},
        )
        return {"policy": decision.model_dump(mode="json"), "status": "policy_decided"}

    def propose(self, state: WorkflowState) -> dict[str, Any]:
        extraction = ExtractedRequest.model_validate(state["extraction"])
        policy = PolicyDecision.model_validate(state["policy"])
        calls = list(state.get("llm_calls", []))
        proposal: ModelProposal | None = None
        last_error: str | None = None
        attempts = 0

        for _ in range(1 + self.runtime.settings.max_llm_retries):
            attempts += 1
            try:
                result = self.runtime.provider.propose(
                    extraction=extraction,
                    policy=policy,
                    request_text=state["request_text"],
                )
                calls.append(_llm_call(result, "propose"))
                data = parse_json_object(result.text)
                proposal = ModelProposal.model_validate(data)
                last_error = None
                break
            except (LLMError, ValidationError, ValueError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"

        fallback = proposal is None
        if proposal is None:
            proposal = ModelProposal(
                action=policy.default_action,
                rationale="Fallback to the policy default after a model error.",
                confidence=0.0,
            )
            self._audit(
                state,
                "error",
                actor="model",
                role=Role.SYSTEM,
                payload={"stage": "propose", "error": last_error},
            )

        self._audit(
            state,
            "action_proposed",
            actor="model",
            role=Role.SYSTEM,
            payload={
                "proposal": proposal.model_dump(mode="json"),
                "fallback": fallback,
                "attempts": attempts,
                "error": last_error,
                "llm_call": calls[-1] if calls else None,
            },
        )
        return {
            "proposal": proposal.model_dump(mode="json"),
            "llm_calls": calls,
            "status": "proposed",
            "error": last_error,
        }

    def verify(self, state: WorkflowState) -> dict[str, Any]:
        extraction = ExtractedRequest.model_validate(state["extraction"])
        policy = PolicyDecision.model_validate(state["policy"])
        proposal = ModelProposal.model_validate(state["proposal"])
        verification = verify_proposal(
            proposal=proposal,
            policy=policy,
            extraction=extraction,
            registry=self.runtime.registry,
        )
        self._audit(
            state,
            "verification_completed",
            actor="verification",
            role=Role.SYSTEM,
            payload={
                "verification": verification.model_dump(mode="json"),
                "proposal": proposal.model_dump(mode="json"),
            },
        )
        if verification.requires_human:
            payload = build_approval_payload(state, verification)
            self._audit(
                state,
                "approval_requested",
                actor="policy",
                role=Role.SYSTEM,
                payload={"approval": payload},
            )
        return {
            "verification": verification.model_dump(mode="json"),
            "status": "pending_approval" if verification.requires_human else "verified",
        }

    def approval(self, state: WorkflowState) -> dict[str, Any]:
        verification = VerificationResult.model_validate(state["verification"])
        policy = PolicyDecision.model_validate(state["policy"])

        if not verification.requires_human:
            result = ApprovalResult(
                decision="auto",
                final_action=verification.final_action,
                reviewer="policy",
                role=Role.SYSTEM,
                note="Auto-approved by policy.",
                auto=True,
            )
            self._audit(
                state,
                "auto_approved",
                actor="policy",
                role=Role.SYSTEM,
                payload={"approval": result.model_dump(mode="json")},
            )
            return {"approval": result.model_dump(mode="json"), "status": "approved"}

        payload = build_approval_payload(state, verification)
        raw_decision = interrupt(payload)

        try:
            decision = ApprovalDecision.model_validate(raw_decision)
            invalid_reason = validate_approval(payload, decision, self.runtime.registry)
        except ValidationError as exc:
            decision = ApprovalDecision(
                decision="reject",
                note=f"Invalid approval payload: {exc}",
                reviewer="unknown",
                role=Role.REVIEWER,
            )
            invalid_reason = "The approval payload was invalid."

        if invalid_reason:
            self._audit(
                state,
                "approval_invalid",
                actor=decision.reviewer,
                role=decision.role,
                payload={"error": invalid_reason, "decision": raw_decision},
            )
            result = ApprovalResult(
                decision="reject",
                final_action=Action.CREATE_TICKET,
                reviewer=decision.reviewer,
                role=decision.role,
                note=f"Invalid approval rejected safely: {invalid_reason}",
                auto=False,
                valid=False,
            )
        else:
            if decision.decision == "approve":
                final_action = verification.final_action
            elif decision.decision == "edit":
                final_action = decision.action or verification.final_action
            else:
                final_action = (
                    Action.CREATE_TICKET
                    if Action.CREATE_TICKET in policy.allowed_actions
                    else policy.default_action
                )
            result = ApprovalResult(
                decision=decision.decision,
                final_action=final_action,
                reviewer=decision.reviewer,
                role=decision.role,
                note=decision.note,
                auto=False,
                valid=True,
            )

        self._audit(
            state,
            "approval_resolved",
            actor=result.reviewer,
            role=result.role,
            payload={"approval": result.model_dump(mode="json")},
        )
        return {
            "approval": result.model_dump(mode="json"),
            "status": "approved" if result.decision != "reject" else "rejected",
        }

    def execute(self, state: WorkflowState) -> dict[str, Any]:
        extraction = ExtractedRequest.model_validate(state["extraction"])
        policy = PolicyDecision.model_validate(state["policy"])
        approval = ApprovalResult.model_validate(state["approval"])
        request_id = state["request_id"]
        execution_role = Role.SYSTEM if approval.auto else approval.role

        tool_calls: list[dict[str, Any]] = []
        employee_call = self.runtime.registry.execute(
            Role.SYSTEM, "lookup_employee", {"email": extraction.requester}
        )
        tool_calls.append(employee_call.model_dump(mode="json"))
        self._audit(
            state,
            "tool_executed",
            actor="system",
            role=Role.SYSTEM,
            payload={"tool": employee_call.model_dump(mode="json")},
        )

        action = approval.final_action
        tool_name = ACTION_TOOL[action]
        args = build_tool_args(
            action,
            extraction=extraction,
            policy=policy,
            approval=approval,
            request_id=request_id,
        )
        call = self.runtime.registry.execute(execution_role, tool_name, args)
        tool_calls.append(call.model_dump(mode="json"))
        self._audit(
            state,
            "tool_executed",
            actor=execution_role.value,
            role=execution_role,
            payload={"tool": call.model_dump(mode="json")},
        )

        status: str = "resolved"
        ticket_id: str | None = None
        message = ""
        failed = (not call.ok) or call.result.get("status") in {"error", "backordered"}

        if failed:
            reason = call.error or str(call.result.get("message", "the tool failed"))
            if action is not Action.CREATE_TICKET:
                fallback_args = build_tool_args(
                    Action.CREATE_TICKET,
                    extraction=extraction,
                    policy=policy,
                    approval=approval,
                    request_id=request_id,
                    note=f"Fallback after {action.value}: {reason}",
                )
                fallback = self.runtime.registry.execute(
                    execution_role, "create_ticket", fallback_args
                )
                tool_calls.append(fallback.model_dump(mode="json"))
                self._audit(
                    state,
                    "tool_executed",
                    actor=execution_role.value,
                    role=execution_role,
                    payload={"tool": fallback.model_dump(mode="json"), "fallback": True},
                )
                if fallback.ok:
                    status = "pending"
                    ticket_id = fallback.result.get("ticket_id")
                    message = (
                        f"{action.value} could not complete: {reason} "
                        f"A follow-up ticket {ticket_id} was created."
                    )
                else:
                    status = "error"
                    message = (
                        f"{action.value} failed: {reason}. "
                        f"Follow-up ticket also failed: {fallback.error}"
                    )
            else:
                status = "error"
                message = f"Ticket creation failed: {reason}"
        else:
            ticket_id = call.result.get("ticket_id")
            message = str(call.result.get("message", f"{action.value} completed."))

        if approval.decision == "reject":
            status = "rejected"
            message = (
                "Reviewer rejected the proposed action and a follow-up ticket was created. "
                f"{approval.note or ''}"
            ).strip()

        resolution = Resolution(
            request_id=request_id,
            status=status,  # type: ignore[arg-type]
            action=approval.final_action,
            route=policy.route,
            message=message,
            ticket_id=ticket_id,
            details={
                "employee": employee_call.result,
                "tool_calls": tool_calls,
                "approval": approval.model_dump(mode="json"),
                "policy": policy.model_dump(mode="json"),
            },
        )
        self._audit(
            state,
            "request_resolved",
            actor=execution_role.value,
            role=execution_role,
            payload={"resolution": resolution.model_dump(mode="json")},
        )
        return {
            "tool_calls": tool_calls,
            "resolution": resolution.model_dump(mode="json"),
            "status": status,
        }


def build_graph(runtime: WorkflowRuntime, checkpointer: Any):
    nodes = WorkflowNodes(runtime)
    graph = StateGraph(WorkflowState)
    graph.add_node("receive", nodes.receive)
    graph.add_node("extract", nodes.extract)
    graph.add_node("policy", nodes.policy)
    graph.add_node("propose", nodes.propose)
    graph.add_node("verify", nodes.verify)
    graph.add_node("approval", nodes.approval)
    graph.add_node("execute", nodes.execute)

    graph.add_edge(START, "receive")
    graph.add_edge("receive", "extract")
    graph.add_edge("extract", "policy")
    graph.add_edge("policy", "propose")
    graph.add_edge("propose", "verify")
    graph.add_edge("verify", "approval")
    graph.add_edge("approval", "execute")
    graph.add_edge("execute", END)
    return graph.compile(checkpointer=checkpointer)
