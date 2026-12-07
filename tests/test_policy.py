"""The policy engine is deterministic and is the source of truth for decisions."""

from __future__ import annotations

import pytest

from intake_resolution.config import Settings
from intake_resolution.models import Action, Category, ExtractedRequest, Priority, Risk, Role
from intake_resolution.policy import decide_policy


def extraction(
    category: Category,
    priority: Priority = Priority.MEDIUM,
    *,
    item: str | None = None,
    application: str | None = None,
    summary: str = "A request",
    confidence: float = 0.9,
) -> ExtractedRequest:
    return ExtractedRequest(
        requester="maya@northstar.example",
        category=category,
        priority=priority,
        summary=summary,
        item=item,
        application=application,
        confidence=confidence,
    )


def test_security_is_always_escalated_to_an_admin(settings: Settings) -> None:
    decision = decide_policy(extraction(Category.SECURITY), settings)

    assert decision.default_action is Action.ESCALATE_SECURITY
    assert decision.route == "Security Operations"
    assert decision.approver_role is Role.ADMIN
    assert decision.risk is Risk.CRITICAL
    assert decision.requires_human is True


def test_sensitive_application_requires_admin(settings: Settings) -> None:
    decision = decide_policy(extraction(Category.SOFTWARE_ACCESS, application="aws"), settings)

    assert decision.default_action is Action.GRANT_ACCESS
    assert decision.approver_role is Role.ADMIN
    assert decision.risk is Risk.HIGH


def test_normal_application_requires_reviewer(settings: Settings) -> None:
    decision = decide_policy(extraction(Category.SOFTWARE_ACCESS, application="figma"), settings)

    assert decision.default_action is Action.GRANT_ACCESS
    assert decision.approver_role is Role.REVIEWER
    assert decision.risk is Risk.MEDIUM


def test_laptop_provisioning_requires_reviewer(settings: Settings) -> None:
    decision = decide_policy(extraction(Category.HARDWARE, item="laptop"), settings)

    assert decision.default_action is Action.PROVISION_LAPTOP
    assert decision.approver_role is Role.REVIEWER
    assert decision.risk is Risk.MEDIUM


def test_non_laptop_hardware_auto_creates_a_ticket(settings: Settings) -> None:
    decision = decide_policy(extraction(Category.HARDWARE, item="monitor"), settings)

    assert decision.default_action is Action.CREATE_TICKET
    assert decision.approver_role is None
    assert decision.requires_human is False
    assert decision.risk is Risk.LOW


def test_high_priority_network_needs_reviewer(settings: Settings) -> None:
    decision = decide_policy(extraction(Category.NETWORK_VPN, Priority.HIGH), settings)

    assert decision.default_action is Action.RESET_VPN
    assert decision.approver_role is Role.REVIEWER
    assert decision.risk is Risk.MEDIUM


def test_critical_network_becomes_an_admin_incident(settings: Settings) -> None:
    decision = decide_policy(extraction(Category.NETWORK_VPN, Priority.CRITICAL), settings)

    assert decision.default_action is Action.CREATE_TICKET
    assert decision.approver_role is Role.ADMIN
    assert decision.risk is Risk.CRITICAL


def test_account_password_reset_requires_reviewer(settings: Settings) -> None:
    decision = decide_policy(
        extraction(Category.ACCOUNT_IDENTITY, summary="I forgot my password"),
        settings,
    )

    assert decision.default_action is Action.RESET_PASSWORD
    assert decision.approver_role is Role.REVIEWER


def test_facilities_routes_automatically(settings: Settings) -> None:
    decision = decide_policy(extraction(Category.FACILITIES), settings)

    assert decision.default_action is Action.ROUTE_TO_TEAM
    assert decision.route == "Facilities"
    assert decision.requires_human is False
    assert decision.risk is Risk.LOW


def test_unclassified_requests_become_a_ticket(settings: Settings) -> None:
    decision = decide_policy(extraction(Category.OTHER), settings)

    assert decision.default_action is Action.CREATE_TICKET
    assert decision.requires_human is False


def test_low_confidence_forces_human_review(settings: Settings) -> None:
    decision = decide_policy(extraction(Category.FACILITIES, confidence=0.4), settings)

    assert decision.default_action is Action.CREATE_TICKET
    assert decision.approver_role is Role.REVIEWER
    assert decision.risk is Risk.MEDIUM
    assert any("confidence" in reason for reason in decision.reasons)


def test_critical_priority_escalates_approver_to_admin(settings: Settings) -> None:
    decision = decide_policy(
        extraction(Category.HARDWARE, Priority.CRITICAL, item="monitor"), settings
    )

    assert decision.approver_role is Role.ADMIN
    assert decision.risk is Risk.CRITICAL


def test_default_action_is_always_in_allowed_actions(settings: Settings) -> None:
    categories = [extraction(category) for category in Category]
    for case in categories:
        decision = decide_policy(case, settings)
        assert decision.default_action in decision.allowed_actions
        assert decision.requires_human == (decision.approver_role is not None)


@pytest.mark.parametrize(
    ("category", "expected_route"),
    [
        (Category.HARDWARE, "IT Hardware"),
        (Category.SOFTWARE_ACCESS, "Identity & Access Management"),
        (Category.NETWORK_VPN, "Network Operations"),
        (Category.ACCOUNT_IDENTITY, "Identity & Access Management"),
        (Category.SECURITY, "Security Operations"),
        (Category.FACILITIES, "Facilities"),
        (Category.OTHER, "Service Desk"),
    ],
)
def test_routes_are_stable(settings: Settings, category: Category, expected_route: str) -> None:
    assert decide_policy(extraction(category), settings).route == expected_route
