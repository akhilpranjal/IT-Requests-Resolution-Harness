"""Shared domain models.

The model-facing schemas (``ExtractedRequest`` and ``ModelProposal``) are deliberately
small. Routing, permissions and risk live in code, not in the model output.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class Role(str, Enum):
    EMPLOYEE = "employee"
    REVIEWER = "reviewer"
    ADMIN = "admin"
    SYSTEM = "system"


HUMAN_ROLES: tuple[Role, ...] = (Role.EMPLOYEE, Role.REVIEWER, Role.ADMIN)
ROLE_RANK: dict[Role, int] = {
    Role.EMPLOYEE: 0,
    Role.REVIEWER: 1,
    Role.ADMIN: 2,
}


def role_rank(role: Role) -> int:
    """Rank a human role. ``SYSTEM`` is intentionally not rankable."""
    return ROLE_RANK.get(role, -1)


class Category(str, Enum):
    HARDWARE = "hardware"
    SOFTWARE_ACCESS = "software_access"
    NETWORK_VPN = "network_vpn"
    ACCOUNT_IDENTITY = "account_identity"
    SECURITY = "security"
    FACILITIES = "facilities"
    OTHER = "other"


class Priority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


PRIORITY_RANK: dict[Priority, int] = {
    Priority.LOW: 0,
    Priority.MEDIUM: 1,
    Priority.HIGH: 2,
    Priority.CRITICAL: 3,
}


class Action(str, Enum):
    RESET_VPN = "reset_vpn"
    RESET_PASSWORD = "reset_password"
    PROVISION_LAPTOP = "provision_laptop"
    GRANT_ACCESS = "grant_access"
    ESCALATE_SECURITY = "escalate_security"
    CREATE_TICKET = "create_ticket"
    ROUTE_TO_TEAM = "route_to_team"


class Risk(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ExtractedRequest(BaseModel):
    """Structured fields extracted by the model. No routing or permission fields."""

    model_config = ConfigDict(extra="forbid")

    requester: str = Field(min_length=3, max_length=320)
    category: Category
    priority: Priority
    summary: str = Field(min_length=1, max_length=500)
    item: str | None = Field(default=None, max_length=80)
    application: str | None = Field(default=None, max_length=80)
    asset_id: str | None = Field(default=None, max_length=40)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("requester")
    @classmethod
    def _normalize_requester(cls, value: str) -> str:
        value = value.strip().lower()
        if not EMAIL_RE.fullmatch(value):
            raise ValueError("requester must be an email address")
        return value

    @field_validator("item", "application")
    @classmethod
    def _normalize_optional(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip().lower()
        return value or None

    @field_validator("asset_id")
    @classmethod
    def _normalize_asset_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip().upper()
        return value or None


class ModelProposal(BaseModel):
    """The model's proposed action. Code verifies this against policy."""

    model_config = ConfigDict(extra="forbid")

    action: Action
    rationale: str = Field(min_length=1, max_length=500)
    confidence: float = Field(ge=0.0, le=1.0)


class PolicyDecision(BaseModel):
    """Deterministic output of the policy engine."""

    model_config = ConfigDict(extra="forbid")

    allowed_actions: list[Action]
    default_action: Action
    route: str
    approver_role: Role | None
    risk: Risk
    requires_human: bool
    reasons: list[str] = Field(default_factory=list)

    @field_validator("allowed_actions")
    @classmethod
    def _actions_are_unique_and_present(cls, value: list[Action]) -> list[Action]:
        if not value:
            raise ValueError("allowed_actions must not be empty")
        if len(set(value)) != len(value):
            raise ValueError("allowed_actions must be unique")
        return value

    @model_validator(mode="after")
    def _default_is_allowed(self) -> PolicyDecision:
        if self.default_action not in self.allowed_actions:
            raise ValueError("default_action must be in allowed_actions")
        if self.requires_human != (self.approver_role is not None):
            raise ValueError("requires_human must match approver_role")
        return self


class VerificationResult(BaseModel):
    """The code-level check between the model proposal and the policy."""

    model_config = ConfigDict(extra="forbid")

    accepted: bool
    proposed_action: Action
    final_action: Action
    overrides: list[str] = Field(default_factory=list)
    requires_human: bool
    approver_role: Role | None
    reasons: list[str] = Field(default_factory=list)


class ApprovalDecision(BaseModel):
    """A human reviewer's response to an approval interrupt."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["approve", "edit", "reject"]
    action: Action | None = None
    note: str | None = Field(default=None, max_length=1000)
    reviewer: str = Field(default="reviewer", min_length=1, max_length=120)
    role: Role = Role.REVIEWER

    @field_validator("reviewer")
    @classmethod
    def _reviewer_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("reviewer must not be blank")
        return value

    @model_validator(mode="after")
    def _validate_edit(self) -> ApprovalDecision:
        if self.decision == "edit" and self.action is None:
            raise ValueError("action is required when decision is 'edit'")
        if self.decision != "edit" and self.action is not None:
            raise ValueError("action is only allowed when decision is 'edit'")
        return self


class ApprovalResult(BaseModel):
    decision: Literal["approve", "edit", "reject", "auto"]
    final_action: Action
    reviewer: str
    role: Role
    note: str | None = None
    auto: bool = False
    valid: bool = True


class ToolCall(BaseModel):
    name: str
    role: Role
    args: dict[str, Any]
    result: dict[str, Any] = Field(default_factory=dict)
    ok: bool = True
    error: str | None = None


class Resolution(BaseModel):
    request_id: str
    status: Literal["resolved", "pending", "rejected", "error"]
    action: Action
    route: str
    message: str
    ticket_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class LLMCall(BaseModel):
    provider: str
    model: str
    stage: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_ms: float
    cost_is_estimate: bool = False


class ToolInfo(BaseModel):
    name: str
    description: str
    allowed_roles: list[Role]
    risk: str
