"""Permissions are enforced by the tool registry, not by the model."""

from __future__ import annotations

from typing import Any

from intake_resolution.models import Role
from intake_resolution.tools import DemoTools, Tool, ToolRegistry, build_registry


def registry() -> ToolRegistry:
    return build_registry(DemoTools())


def test_permission_matrix_matches_the_documented_roles() -> None:
    matrix = registry().matrix()

    assert matrix["lookup_employee"] == {
        "employee": True,
        "reviewer": True,
        "admin": True,
        "system": True,
    }
    assert matrix["reset_vpn_session"] == {
        "employee": False,
        "reviewer": True,
        "admin": True,
        "system": True,
    }
    assert matrix["grant_application_access"] == {
        "employee": False,
        "reviewer": True,
        "admin": True,
        "system": False,
    }
    assert matrix["escalate_to_security"] == {
        "employee": False,
        "reviewer": False,
        "admin": True,
        "system": True,
    }


def test_employee_cannot_execute_reviewer_tools() -> None:
    call = registry().execute(Role.EMPLOYEE, "reset_vpn_session", {"email": "maya@x.example"})

    assert call.ok is False
    assert "not allowed" in call.error


def test_reviewer_can_reset_a_vpn_session() -> None:
    call = registry().execute(Role.REVIEWER, "reset_vpn_session", {"email": "maya@x.example"})

    assert call.ok is True
    assert call.result["status"] == "ok"
    assert call.result["session_id"].startswith("VPN-")


def test_only_admin_and_system_can_escalate_security() -> None:
    reg = registry()

    assert reg.execute(Role.REVIEWER, "escalate_to_security", {}).ok is False
    assert reg.execute(Role.ADMIN, "escalate_to_security", {}).ok is True
    assert reg.execute(Role.SYSTEM, "escalate_to_security", {}).ok is True


def test_unknown_tool_is_an_error() -> None:
    call = registry().execute(Role.ADMIN, "drop_database", {})

    assert call.ok is False
    assert "Unknown tool" in call.error


def test_tool_exceptions_are_captured() -> None:
    def boom(args: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("exploded")

    reg = ToolRegistry(
        [Tool(name="boom", description="fail", allowed_roles=frozenset({Role.ADMIN}), handler=boom)]
    )
    call = reg.execute(Role.ADMIN, "boom", {})

    assert call.ok is False
    assert "RuntimeError: exploded" in call.error


def test_inventory_is_decremented_by_laptop_provisioning() -> None:
    tools = DemoTools()
    reg = build_registry(tools)

    call = reg.execute(Role.REVIEWER, "provision_laptop", {"item": "laptop"})

    assert call.ok is True
    assert call.result["status"] == "ok"
    assert tools.inventory["laptop"] == 24


def test_granting_an_unknown_application_is_a_tool_error() -> None:
    call = registry().execute(Role.REVIEWER, "grant_application_access", {"application": "myspace"})

    assert call.ok is True
    assert call.result["status"] == "error"
    assert "catalog" in call.result["message"]


def test_okta_is_in_the_application_catalog() -> None:
    call = registry().execute(Role.REVIEWER, "grant_application_access", {"application": "okta"})

    assert call.ok is True
    assert call.result["status"] == "ok"
