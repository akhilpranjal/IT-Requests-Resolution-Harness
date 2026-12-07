"""Append-only, hash-chained audit log.

Each event's hash covers the previous hash plus the canonical event body. Editing or
removing a line breaks the chain, which makes tampering visible in ``verify()``.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .models import Role

GENESIS = "GENESIS"


class AuditError(RuntimeError):
    pass


class AuditLog:
    def __init__(self, path: Path, *, fsync: bool = True):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fsync = fsync
        self._lock = threading.Lock()
        self._last_hash = self._read_last_hash()

    @staticmethod
    def _canonical(value: Any) -> str:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
            ensure_ascii=False,
        )

    @classmethod
    def _compute_hash(cls, event: dict[str, Any]) -> str:
        body = {key: value for key, value in event.items() if key != "hash"}
        material = f"{event.get('prev_hash', GENESIS)}|{cls._canonical(body)}"
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def _read_last_hash(self) -> str:
        if not self.path.exists():
            return GENESIS
        last_line = ""
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    last_line = line
        if not last_line:
            return GENESIS
        try:
            return str(json.loads(last_line)["hash"])
        except (json.JSONDecodeError, KeyError) as exc:
            raise AuditError(f"Audit log is corrupt: {self.path}") from exc

    def append(
        self,
        *,
        request_id: str,
        event_type: str,
        actor: str,
        role: Role | str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        with self._lock:
            event: dict[str, Any] = {
                "event_id": uuid.uuid4().hex,
                "request_id": request_id,
                "timestamp": datetime.now(UTC).isoformat(),
                "actor": actor,
                "role": role.value if isinstance(role, Role) else str(role),
                "event_type": event_type,
                "payload": payload,
                "prev_hash": self._last_hash,
            }
            event["hash"] = self._compute_hash(event)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(self._canonical(event) + "\n")
                handle.flush()
                if self._fsync:
                    os.fsync(handle.fileno())
            self._last_hash = event["hash"]
            return event

    def read(self, request_id: str | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        events: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if request_id is None or event.get("request_id") == request_id:
                    events.append(event)
        if limit is not None:
            return events[-limit:]
        return events

    def verify(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"valid": True, "events": 0, "broken_at": None, "reason": None}
        expected_prev = GENESIS
        events = 0
        with self.path.open("r", encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError as exc:
                    return {
                        "valid": False,
                        "events": events,
                        "broken_at": index,
                        "reason": f"invalid JSON: {exc}",
                    }
                if event.get("prev_hash") != expected_prev:
                    return {
                        "valid": False,
                        "events": events,
                        "broken_at": index,
                        "reason": "prev_hash does not match the previous event",
                    }
                recomputed = self._compute_hash(event)
                if event.get("hash") != recomputed:
                    return {
                        "valid": False,
                        "events": events,
                        "broken_at": index,
                        "reason": "event hash does not match its contents",
                    }
                expected_prev = event["hash"]
                events += 1
        return {"valid": True, "events": events, "broken_at": None, "reason": None}

    def list_requests(self, limit: int = 50) -> list[dict[str, Any]]:
        summaries: dict[str, dict[str, Any]] = {}
        for event in self.read():
            request_id = str(event.get("request_id", ""))
            if not request_id:
                continue
            summary = summaries.setdefault(
                request_id,
                {
                    "request_id": request_id,
                    "requester": None,
                    "summary": None,
                    "status": "in_progress",
                    "category": None,
                    "priority": None,
                    "risk": None,
                    "route": None,
                    "action": None,
                    "ticket_id": None,
                    "created_at": event.get("timestamp"),
                    "updated_at": event.get("timestamp"),
                    "event_count": 0,
                },
            )
            summary["updated_at"] = event.get("timestamp")
            summary["event_count"] += 1
            event_type = event.get("event_type")
            payload = event.get("payload", {})
            if event_type == "request_received":
                summary["requester"] = payload.get("requester")
                summary["summary"] = payload.get("summary") or str(payload.get("text", ""))[:140]
                summary["created_at"] = event.get("timestamp")
            elif event_type == "extraction_completed":
                extraction = payload.get("extraction", {})
                summary["category"] = extraction.get("category")
                summary["priority"] = extraction.get("priority")
            elif event_type == "policy_decided":
                policy = payload.get("policy", {})
                summary["route"] = policy.get("route")
                summary["risk"] = policy.get("risk")
            elif event_type == "verification_completed":
                verification = payload.get("verification", {})
                summary["action"] = verification.get("final_action")
            elif event_type == "approval_requested":
                summary["status"] = "pending_approval"
            elif event_type in {"approval_resolved", "auto_approved"}:
                summary["status"] = "approved"
            elif event_type == "request_resolved":
                resolution = payload.get("resolution", {})
                summary["status"] = resolution.get("status", "resolved")
                summary["action"] = resolution.get("action", summary["action"])
                summary["route"] = resolution.get("route", summary["route"])
                summary["ticket_id"] = resolution.get("ticket_id")
            elif event_type == "error":
                summary["status"] = "error"
        ordered = sorted(
            summaries.values(),
            key=lambda item: item.get("updated_at") or "",
            reverse=True,
        )
        return ordered[:limit]
