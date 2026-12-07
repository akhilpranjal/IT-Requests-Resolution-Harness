"""Deterministic policy engine.

This is the part the model is *not* allowed to decide. The model extracts fields and
proposes an action; this module maps the fields to an allowed action set, a route,
a risk level and the minimum human approver role.
"""

from __future__ import annotations

from .config import Settings
from .models import Action, Category, ExtractedRequest, PolicyDecision, Priority, Risk, Role

RISK_ORDER = [Risk.LOW, Risk.MEDIUM, Risk.HIGH, Risk.CRITICAL]


def _bump_risk(risk: Risk) -> Risk:
    index = RISK_ORDER.index(risk)
    return RISK_ORDER[min(index + 1, len(RISK_ORDER) - 1)]


def decide_policy(extraction: ExtractedRequest, settings: Settings) -> PolicyDecision:
    """Apply the service-desk policy to extracted fields.

    Rules are intentionally explicit and readable. There is no model call in this
    function, which makes every decision reproducible and unit-testable.
    """

    category = extraction.category
    priority = extraction.priority
    item = extraction.item
    application = extraction.application
    summary = extraction.summary.lower()
    reasons: list[str] = []

    if category is Category.SECURITY:
        allowed = [Action.ESCALATE_SECURITY, Action.CREATE_TICKET]
        default = Action.ESCALATE_SECURITY
        route = "Security Operations"
        approver: Role | None = Role.ADMIN
        risk = Risk.CRITICAL
        reasons.append("Security requests are always escalated and require an admin.")

    elif category is Category.SOFTWARE_ACCESS:
        allowed = [Action.GRANT_ACCESS, Action.CREATE_TICKET]
        default = Action.GRANT_ACCESS if application else Action.CREATE_TICKET
        route = "Identity & Access Management"
        if application in settings.sensitive_apps:
            approver = Role.ADMIN
            risk = Risk.HIGH
            reasons.append(
                f"'{application}' is a sensitive application and requires admin approval."
            )
        else:
            approver = Role.REVIEWER
            risk = Risk.MEDIUM
            reasons.append("Application access requires reviewer approval.")

    elif category is Category.HARDWARE:
        route = "IT Hardware"
        if item == "laptop":
            allowed = [Action.PROVISION_LAPTOP, Action.CREATE_TICKET]
            default = Action.PROVISION_LAPTOP
            approver = Role.REVIEWER
            risk = Risk.MEDIUM
            reasons.append("Laptop provisioning changes inventory and requires reviewer approval.")
        else:
            allowed = [Action.CREATE_TICKET]
            default = Action.CREATE_TICKET
            approver = None
            risk = Risk.LOW
            reasons.append("Non-laptop hardware requests become a hardware-queue ticket.")

    elif category is Category.NETWORK_VPN:
        route = "Network Operations"
        if priority is Priority.CRITICAL:
            allowed = [Action.CREATE_TICKET, Action.RESET_VPN]
            default = Action.CREATE_TICKET
            approver = Role.ADMIN
            risk = Risk.CRITICAL
            reasons.append(
                "A critical network event is treated as an incident, not a session reset."
            )
        else:
            allowed = [Action.RESET_VPN, Action.CREATE_TICKET]
            default = Action.RESET_VPN
            if priority is Priority.HIGH:
                approver = Role.REVIEWER
                risk = Risk.MEDIUM
                reasons.append("High-priority network issues require reviewer approval.")
            else:
                approver = None
                risk = Risk.LOW
                reasons.append("Low/medium network issues can be reset automatically.")

    elif category is Category.ACCOUNT_IDENTITY:
        route = "Identity & Access Management"
        allowed = [Action.RESET_PASSWORD, Action.CREATE_TICKET]
        default = (
            Action.RESET_PASSWORD
            if ("password" in summary or "locked" in summary)
            else Action.CREATE_TICKET
        )
        approver = Role.REVIEWER
        risk = Risk.MEDIUM
        reasons.append("Identity changes require reviewer approval.")

    elif category is Category.FACILITIES:
        route = "Facilities"
        allowed = [Action.ROUTE_TO_TEAM, Action.CREATE_TICKET]
        if priority is Priority.CRITICAL:
            default = Action.CREATE_TICKET
            approver = Role.ADMIN
            risk = Risk.CRITICAL
            reasons.append("A critical facilities event requires an admin and an incident ticket.")
        else:
            default = Action.ROUTE_TO_TEAM
            approver = None
            risk = Risk.LOW
            reasons.append("Facilities requests are routed to the facilities queue automatically.")

    else:
        route = "Service Desk"
        allowed = [Action.CREATE_TICKET, Action.ROUTE_TO_TEAM]
        default = Action.CREATE_TICKET
        approver = None
        risk = Risk.LOW
        reasons.append("Unclassified requests become a service desk ticket.")

    # Verification gate #1: low extraction confidence always gets a human.
    if extraction.confidence < settings.confidence_threshold:
        if Action.CREATE_TICKET not in allowed:
            allowed.append(Action.CREATE_TICKET)
        default = Action.CREATE_TICKET
        if approver is None:
            approver = Role.REVIEWER
        risk = _bump_risk(risk)
        reasons.append(
            f"Extraction confidence {extraction.confidence:.2f} is below "
            f"{settings.confidence_threshold:.2f}; human review is required."
        )

    # Verification gate #2: critical priority always needs an admin.
    if priority is Priority.CRITICAL and approver is not Role.ADMIN:
        approver = Role.ADMIN
        risk = Risk.CRITICAL
        reasons.append("Critical priority requires admin approval.")

    return PolicyDecision(
        allowed_actions=allowed,
        default_action=default,
        route=route,
        approver_role=approver,
        risk=risk,
        requires_human=approver is not None,
        reasons=reasons,
    )
