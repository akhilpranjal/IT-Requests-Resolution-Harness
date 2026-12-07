"""Verification is the code-level gate between the model proposal and the action."""

from __future__ import annotations

from intake_resolution.config import Settings
from intake_resolution.graph import verify_proposal
from intake_resolution.models import (
    Action,
    Category,
    ExtractedRequest,
    ModelProposal,
    PolicyDecision,
    Priority,
    Risk,
    Role,
)
from intake_resolution.policy import decide_policy
from intake_resolution.tools import DemoTools, build_registry


def extraction(**overrides) -> ExtractedRequest:
    values = {
        "requester": "maya@northstar.example",
        "category": Category.HARDWARE,
        "priority": Priority.MEDIUM,
        "summary": "I need a monitor",
        "confidence": 0.9,
    }
    values.update(overrides)
    return ExtractedRequest(**values)


def proposal(action: Action, confidence: float = 0.9) -> ModelProposal:
    return ModelProposal(action=action, rationale="test", confidence=confidence)


def test_disallowed_action_is_overridden_by_policy_default(settings: Settings) -> None:
    case = extraction(category=Category.HARDWARE, item="monitor")
    policy = decide_policy(case, settings)
    result = verify_proposal(
        proposal=proposal(Action.PROVISION_LAPTOP),
        policy=policy,
        extraction=case,
        registry=build_registry(DemoTools()),
    )

    assert result.accepted is False
    assert result.final_action is Action.CREATE_TICKET
    assert result.overrides


def test_allowed_action_is_accepted(settings: Settings) -> None:
    case = extraction(category=Category.HARDWARE, item="laptop")
    policy = decide_policy(case, settings)
    result = verify_proposal(
        proposal=proposal(Action.PROVISION_LAPTOP),
        policy=policy,
        extraction=case,
        registry=build_registry(DemoTools()),
    )

    assert result.accepted is True
    assert result.final_action is Action.PROVISION_LAPTOP
    assert result.overrides == []


def test_grant_access_without_an_application_falls_back_to_a_ticket(
    settings: Settings,
) -> None:
    case = extraction(category=Category.SOFTWARE_ACCESS, application=None)
    policy = decide_policy(case, settings)
    result = verify_proposal(
        proposal=proposal(Action.GRANT_ACCESS),
        policy=policy,
        extraction=case,
        registry=build_registry(DemoTools()),
    )

    assert result.final_action is Action.CREATE_TICKET
    assert any("named application" in item for item in result.overrides)


def test_laptop_provisioning_requires_a_laptop(settings: Settings) -> None:
    case = extraction(category=Category.HARDWARE, item="monitor")
    # Hand-built policy that allows provisioning so the item guard is reached.
    policy = PolicyDecision(
        allowed_actions=[Action.PROVISION_LAPTOP, Action.CREATE_TICKET],
        default_action=Action.PROVISION_LAPTOP,
        route="IT Hardware",
        approver_role=Role.REVIEWER,
        risk=Risk.MEDIUM,
        requires_human=True,
        reasons=["synthetic"],
    )
    result = verify_proposal(
        proposal=proposal(Action.PROVISION_LAPTOP),
        policy=policy,
        extraction=case,
        registry=build_registry(DemoTools()),
    )

    assert result.final_action is Action.CREATE_TICKET
    assert any("laptop item" in item for item in result.overrides)


def test_action_the_required_role_cannot_execute_falls_back_to_a_ticket() -> None:
    # A hand-built policy with no approver: execution would run as SYSTEM, and the
    # access-granting tool deliberately excludes SYSTEM.
    case = extraction(category=Category.SOFTWARE_ACCESS, application="figma")
    policy = PolicyDecision(
        allowed_actions=[Action.GRANT_ACCESS, Action.CREATE_TICKET],
        default_action=Action.GRANT_ACCESS,
        route="Identity & Access Management",
        approver_role=None,
        risk=Risk.MEDIUM,
        requires_human=False,
        reasons=["synthetic"],
    )
    result = verify_proposal(
        proposal=proposal(Action.GRANT_ACCESS),
        policy=policy,
        extraction=case,
        registry=build_registry(DemoTools()),
    )

    assert result.final_action is Action.CREATE_TICKET
    assert any("cannot execute" in item for item in result.overrides)


def test_low_proposal_confidence_adds_a_human_reviewer(settings: Settings) -> None:
    case = extraction(category=Category.HARDWARE, item="monitor")
    policy = decide_policy(case, settings)
    result = verify_proposal(
        proposal=proposal(Action.CREATE_TICKET, confidence=0.3),
        policy=policy,
        extraction=case,
        registry=build_registry(DemoTools()),
    )

    assert result.requires_human is True
    assert result.approver_role is Role.REVIEWER
    assert any("confidence" in reason for reason in result.reasons)
