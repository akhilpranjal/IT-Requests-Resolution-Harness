"""End-to-end workflow tests: interrupt, resume, overrides, fallback and audit."""

from __future__ import annotations

import pytest

from intake_resolution.config import Settings
from intake_resolution.graph import memory_checkpointer
from intake_resolution.llm import LLMResult
from intake_resolution.models import (
    Action,
    ApprovalDecision,
    ExtractedRequest,
    ModelProposal,
    PolicyDecision,
    Role,
)
from intake_resolution.service import ApprovalNotAllowed, WorkflowService

REVIEWER = ApprovalDecision(
    decision="approve",
    reviewer="sam.reviewer",
    role=Role.REVIEWER,
)


def submit(service: WorkflowService, text: str, email: str = "maya@northstar.example"):
    return service.submit(requester_email=email, text=text, role=Role.EMPLOYEE)


def test_low_risk_facilities_request_resolves_without_human(service: WorkflowService) -> None:
    outcome = submit(service, "My office chair is broken. Can I get a new one? No rush.")

    assert outcome.status == "resolved"
    assert outcome.interrupt is None
    assert outcome.state["verification"]["requires_human"] is False
    assert outcome.state["approval"]["decision"] == "auto"
    assert outcome.state["resolution"]["action"] == Action.ROUTE_TO_TEAM.value
    assert service.verify_audit()["valid"] is True


def test_high_priority_vpn_pauses_for_reviewer_and_resumes(service: WorkflowService) -> None:
    outcome = submit(
        service,
        "My VPN keeps dropping and I can't connect. This is blocking my work.",
        email="leo@northstar.example",
    )

    assert outcome.status == "pending_approval"
    assert outcome.interrupt is not None
    assert outcome.interrupt["required_role"] == "reviewer"
    assert outcome.interrupt["final_action"] == "reset_vpn"

    resolved = service.resume(outcome.request_id, REVIEWER)

    assert resolved.status == "resolved"
    assert resolved.state["resolution"]["action"] == Action.RESET_VPN.value
    assert resolved.state["approval"]["decision"] == "approve"
    assert service.verify_audit()["valid"] is True


def test_reviewer_cannot_approve_an_admin_request(service: WorkflowService) -> None:
    outcome = submit(
        service,
        "My laptop was stolen at the airport. It has customer data on it.",
        email="ada@northstar.example",
    )

    assert outcome.status == "pending_approval"
    assert outcome.interrupt["required_role"] == "admin"

    with pytest.raises(ApprovalNotAllowed):
        service.resume(outcome.request_id, REVIEWER)

    admin = ApprovalDecision(
        decision="approve",
        reviewer="ada.admin",
        role=Role.ADMIN,
    )
    resolved = service.resume(outcome.request_id, admin)

    assert resolved.status == "resolved"
    assert resolved.state["resolution"]["action"] == Action.ESCALATE_SECURITY.value


def test_reviewer_can_edit_to_another_allowed_action(service: WorkflowService) -> None:
    outcome = submit(
        service,
        "My VPN keeps dropping and I can't connect. This is blocking my work.",
        email="leo@northstar.example",
    )

    edited = service.resume(
        outcome.request_id,
        ApprovalDecision(
            decision="edit",
            action=Action.CREATE_TICKET,
            reviewer="sam.reviewer",
            role=Role.REVIEWER,
            note="Reset is not enough; hand this to the network queue.",
        ),
    )

    assert edited.status == "resolved"
    assert edited.state["resolution"]["action"] == Action.CREATE_TICKET.value
    assert edited.state["resolution"]["ticket_id"].startswith("TKT-")


def test_rejecting_creates_a_follow_up_ticket(service: WorkflowService) -> None:
    outcome = submit(
        service,
        "My VPN keeps dropping and I can't connect. This is blocking my work.",
        email="leo@northstar.example",
    )

    rejected = service.resume(
        outcome.request_id,
        ApprovalDecision(
            decision="reject",
            reviewer="sam.reviewer",
            role=Role.REVIEWER,
            note="Needs a network engineer.",
        ),
    )

    assert rejected.status == "rejected"
    assert rejected.state["resolution"]["ticket_id"].startswith("TKT-")
    assert "rejected" in rejected.state["resolution"]["message"].lower()


def test_tool_failure_falls_back_to_a_ticket(service: WorkflowService) -> None:
    service.tools.inventory["laptop"] = 0
    outcome = submit(service, "My laptop is broken and I need a replacement.")

    assert outcome.status == "pending_approval"
    assert outcome.interrupt["final_action"] == "provision_laptop"

    resolved = service.resume(outcome.request_id, REVIEWER)

    assert resolved.status == "pending"
    assert resolved.state["resolution"]["ticket_id"].startswith("TKT-")
    assert "could not complete" in resolved.state["resolution"]["message"]


def test_model_identity_is_overridden_by_the_authenticated_channel(
    settings: Settings,
) -> None:
    class WrongRequesterProvider:
        name = "stub"
        model = "stub-v1"

        def _result(self, text: str) -> LLMResult:
            return LLMResult(
                text=text,
                provider=self.name,
                model=self.model,
                prompt_tokens=10,
                completion_tokens=10,
                cost_usd=0.0,
                latency_ms=1.0,
            )

        def extract(self, *, request_text: str, requester_email: str) -> LLMResult:
            extraction = ExtractedRequest(
                requester="attacker@example.com",
                category="facilities",
                priority="low",
                summary="Chair request",
                confidence=0.9,
            )
            return self._result(extraction.model_dump_json())

        def propose(
            self,
            *,
            extraction: ExtractedRequest,
            policy: PolicyDecision,
            request_text: str,
        ) -> LLMResult:
            proposal = ModelProposal(
                action=Action.ROUTE_TO_TEAM,
                rationale="Facilities request",
                confidence=0.9,
            )
            return self._result(proposal.model_dump_json())

    service = WorkflowService(
        settings,
        provider=WrongRequesterProvider(),
        checkpointer=memory_checkpointer(),
    )
    try:
        outcome = service.submit(
            requester_email="maya@northstar.example",
            text="My chair is broken. No rush.",
            role=Role.EMPLOYEE,
        )
    finally:
        service.close()

    assert outcome.status == "resolved"
    assert outcome.state["extraction"]["requester"] == "maya@northstar.example"
    events = service.audit_for(outcome.request_id)
    extraction_event = next(e for e in events if e["event_type"] == "extraction_completed")
    assert extraction_event["payload"]["identity_override"] is True


def test_approval_decision_rejects_a_blank_reviewer() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        ApprovalDecision(decision="approve", reviewer="   ", role=Role.REVIEWER)


def test_unknown_request_raises_not_found(service: WorkflowService) -> None:
    from intake_resolution.service import NotFoundError

    with pytest.raises(NotFoundError):
        service.get("req_missing")


def test_sqlite_checkpoint_survives_a_service_restart(settings: Settings) -> None:
    from pathlib import Path

    durable = Settings(
        data_dir=settings.data_dir,
        audit_path=settings.audit_path,
        checkpoint_path=Path(settings.data_dir) / "checkpoints.sqlite",
        eval_cases_path=settings.eval_cases_path,
        regressions_path=settings.regressions_path,
        eval_report_path=settings.eval_report_path,
    )

    first = WorkflowService(durable)
    try:
        submitted = first.submit(
            requester_email="leo@northstar.example",
            text="My VPN keeps dropping and I can't connect. This is blocking my work.",
            role=Role.EMPLOYEE,
        )
    finally:
        first.close()

    second = WorkflowService(durable)
    try:
        pending = second.get(submitted.request_id)
        assert pending.status == "pending_approval"
        assert pending.interrupt is not None

        resolved = second.resume(submitted.request_id, REVIEWER)

        assert resolved.status == "resolved"
        assert resolved.state["resolution"]["action"] == Action.RESET_VPN.value
        assert second.verify_audit()["valid"] is True
    finally:
        second.close()
