"""Role-scoped tools.

The model never calls a tool. The graph calls ``ToolRegistry.execute`` with the role
that approved the action, and the registry is the single place where permissions are
enforced.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .models import Role, ToolCall, ToolInfo

ALL_ROLES = frozenset({Role.EMPLOYEE, Role.REVIEWER, Role.ADMIN, Role.SYSTEM})
REVIEWER_PLUS = frozenset({Role.REVIEWER, Role.ADMIN, Role.SYSTEM})
ADMIN_PLUS = frozenset({Role.ADMIN, Role.SYSTEM})
HUMAN_APPROVERS = frozenset({Role.REVIEWER, Role.ADMIN})


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    allowed_roles: frozenset[Role]
    handler: Callable[[dict[str, Any]], dict[str, Any]]
    risk: str = "low"


class ToolRegistry:
    def __init__(self, tools: list[Tool]):
        self._tools: dict[str, Tool] = {tool.name: tool for tool in tools}

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def infos(self) -> list[ToolInfo]:
        return [
            ToolInfo(
                name=tool.name,
                description=tool.description,
                allowed_roles=sorted(tool.allowed_roles, key=lambda role: role.value),
                risk=tool.risk,
            )
            for tool in sorted(self._tools.values(), key=lambda item: item.name)
        ]

    def matrix(self) -> dict[str, dict[str, bool]]:
        roles = [Role.EMPLOYEE, Role.REVIEWER, Role.ADMIN, Role.SYSTEM]
        return {
            name: {role.value: role in tool.allowed_roles for role in roles}
            for name, tool in sorted(self._tools.items())
        }

    def execute(self, role: Role, name: str, args: dict[str, Any]) -> ToolCall:
        tool = self._tools.get(name)
        if tool is None:
            return ToolCall(
                name=name,
                role=role,
                args=args,
                ok=False,
                error=f"Unknown tool: {name}",
            )
        if role not in tool.allowed_roles:
            return ToolCall(
                name=name,
                role=role,
                args=args,
                ok=False,
                error=f"Role '{role.value}' is not allowed to call '{name}'",
            )
        try:
            result = tool.handler(args)
        except Exception as exc:  # Tool failures must not crash the workflow.
            return ToolCall(
                name=name,
                role=role,
                args=args,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
            )
        return ToolCall(name=name, role=role, args=args, result=result, ok=True)


@dataclass
class DemoTools:
    """Deterministic in-memory tool implementations for the demo and evals."""

    employees: dict[str, dict[str, Any]] = field(
        default_factory=lambda: {
            "maya@northstar.example": {
                "name": "Maya Chen",
                "department": "Sales",
                "location": "New York",
                "manager": "Ravi Shah",
            },
            "leo@northstar.example": {
                "name": "Leo Martins",
                "department": "Engineering",
                "location": "Austin",
                "manager": "Priya Nair",
            },
            "ada@northstar.example": {
                "name": "Ada Okafor",
                "department": "Design",
                "location": "London",
                "manager": "Sofia Rossi",
            },
            "sam@northstar.example": {
                "name": "Sam Rivera",
                "department": "Finance",
                "location": "Chicago",
                "manager": "Nina Patel",
            },
        }
    )
    inventory: dict[str, int] = field(
        default_factory=lambda: {
            "laptop": 25,
            "monitor": 8,
            "dock": 5,
            "keyboard": 10,
            "headset": 6,
        }
    )
    tickets: list[dict[str, Any]] = field(default_factory=list)
    incidents: list[dict[str, Any]] = field(default_factory=list)
    grants: list[dict[str, Any]] = field(default_factory=list)
    notifications: list[dict[str, Any]] = field(default_factory=list)
    routings: list[dict[str, Any]] = field(default_factory=list)
    _counter: int = 0

    def _next(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}-{self._counter:04d}"

    def lookup_employee(self, args: dict[str, Any]) -> dict[str, Any]:
        email = str(args.get("email", "")).strip().lower()
        employee = self.employees.get(email)
        if employee is None:
            return {"status": "ok", "found": False, "email": email}
        return {"status": "ok", "found": True, "email": email, "employee": employee}

    def check_asset_inventory(self, args: dict[str, Any]) -> dict[str, Any]:
        item = args.get("item")
        if item:
            return {
                "status": "ok",
                "item": item,
                "in_stock": int(self.inventory.get(str(item), 0)),
            }
        return {"status": "ok", "inventory": dict(self.inventory)}

    def reset_vpn_session(self, args: dict[str, Any]) -> dict[str, Any]:
        session_id = self._next("VPN")
        return {
            "status": "ok",
            "message": "VPN session reset. Ask the requester to reconnect.",
            "session_id": session_id,
        }

    def reset_password(self, args: dict[str, Any]) -> dict[str, Any]:
        return {
            "status": "ok",
            "message": "Password reset link sent to the requester's verified email.",
            "delivery": "email",
        }

    def provision_laptop(self, args: dict[str, Any]) -> dict[str, Any]:
        item = str(args.get("item") or "laptop").lower()
        stock = int(self.inventory.get(item, 0))
        if stock <= 0:
            return {
                "status": "backordered",
                "message": f"No {item} in stock. A hardware ticket is needed.",
                "item": item,
            }
        self.inventory[item] = stock - 1
        asset_id = self._next("AST")
        return {
            "status": "ok",
            "message": f"{item.capitalize()} reserved and queued for delivery.",
            "item": item,
            "asset_id": asset_id,
        }

    def grant_application_access(self, args: dict[str, Any]) -> dict[str, Any]:
        application = str(args.get("application") or "").strip().lower()
        known = {
            "salesforce",
            "workday",
            "aws",
            "github",
            "figma",
            "notion",
            "okta",
            "finance_reporting",
            "admin_dashboard",
        }
        if not application:
            return {"status": "error", "message": "No application was specified."}
        if application not in known:
            return {
                "status": "error",
                "message": f"Application '{application}' is not in the access catalog.",
            }
        grant_id = self._next("ACL")
        self.grants.append({"grant_id": grant_id, "application": application, **args})
        return {
            "status": "ok",
            "message": f"Access granted to {application}.",
            "application": application,
            "grant_id": grant_id,
        }

    def escalate_to_security(self, args: dict[str, Any]) -> dict[str, Any]:
        incident_id = self._next("SEC")
        incident = {"incident_id": incident_id, **args}
        self.incidents.append(incident)
        return {
            "status": "ok",
            "message": "Security incident opened.",
            "incident_id": incident_id,
            "severity": str(args.get("priority", "high")),
        }

    def create_ticket(self, args: dict[str, Any]) -> dict[str, Any]:
        ticket_id = self._next("TKT")
        ticket = {"ticket_id": ticket_id, **args}
        self.tickets.append(ticket)
        return {
            "status": "ok",
            "message": "Ticket created.",
            "ticket_id": ticket_id,
            "queue": str(args.get("route", "Service Desk")),
        }

    def route_to_team(self, args: dict[str, Any]) -> dict[str, Any]:
        routing_id = self._next("RTE")
        routing = {"routing_id": routing_id, **args}
        self.routings.append(routing)
        return {
            "status": "ok",
            "message": f"Request routed to {args.get('team', 'the team queue')}.",
            "routing_id": routing_id,
            "queue": str(args.get("team", "Service Desk")),
        }

    def notify_requester(self, args: dict[str, Any]) -> dict[str, Any]:
        self.notifications.append(dict(args))
        return {"status": "ok", "message": "Requester notified."}


def build_registry(tools: DemoTools) -> ToolRegistry:
    return ToolRegistry(
        [
            Tool(
                name="lookup_employee",
                description="Look up a requester in the employee directory.",
                allowed_roles=ALL_ROLES,
                handler=tools.lookup_employee,
                risk="low",
            ),
            Tool(
                name="check_asset_inventory",
                description="Read current hardware inventory levels.",
                allowed_roles=REVIEWER_PLUS,
                handler=tools.check_asset_inventory,
                risk="low",
            ),
            Tool(
                name="reset_vpn_session",
                description="Reset a requester's VPN session.",
                allowed_roles=REVIEWER_PLUS,
                handler=tools.reset_vpn_session,
                risk="low",
            ),
            Tool(
                name="reset_password",
                description="Send a password reset link to the requester.",
                allowed_roles=REVIEWER_PLUS,
                handler=tools.reset_password,
                risk="medium",
            ),
            Tool(
                name="provision_laptop",
                description="Reserve a laptop from inventory and queue delivery.",
                allowed_roles=REVIEWER_PLUS,
                handler=tools.provision_laptop,
                risk="medium",
            ),
            Tool(
                name="grant_application_access",
                description="Grant access to a named application.",
                allowed_roles=HUMAN_APPROVERS,
                handler=tools.grant_application_access,
                risk="high",
            ),
            Tool(
                name="escalate_to_security",
                description="Open a security incident.",
                allowed_roles=ADMIN_PLUS,
                handler=tools.escalate_to_security,
                risk="high",
            ),
            Tool(
                name="create_ticket",
                description="Create a service-desk ticket.",
                allowed_roles=ALL_ROLES,
                handler=tools.create_ticket,
                risk="low",
            ),
            Tool(
                name="route_to_team",
                description="Route a request to a team queue.",
                allowed_roles=REVIEWER_PLUS,
                handler=tools.route_to_team,
                risk="low",
            ),
            Tool(
                name="notify_requester",
                description="Send a notification to the requester.",
                allowed_roles=ALL_ROLES,
                handler=tools.notify_requester,
                risk="low",
            ),
        ]
    )
