"""The audit log is append-only and tampering is detectable."""

from __future__ import annotations

import json
from pathlib import Path

from intake_resolution.audit import AuditLog
from intake_resolution.models import Role


def make_log(tmp_path: Path) -> AuditLog:
    return AuditLog(tmp_path / "audit.jsonl", fsync=False)


def append_three(log: AuditLog) -> None:
    for index in range(3):
        log.append(
            request_id="req_1",
            event_type="test_event",
            actor="tester",
            role=Role.SYSTEM,
            payload={"index": index},
        )


def test_chain_is_valid_and_links_events(tmp_path: Path) -> None:
    log = make_log(tmp_path)
    append_three(log)

    report = log.verify()

    assert report == {"valid": True, "events": 3, "broken_at": None, "reason": None}
    events = log.read()
    assert events[0]["prev_hash"] == "GENESIS"
    assert events[1]["prev_hash"] == events[0]["hash"]
    assert events[2]["prev_hash"] == events[1]["hash"]


def test_reopening_the_log_continues_the_chain(tmp_path: Path) -> None:
    first = make_log(tmp_path)
    append_three(first)

    second = make_log(tmp_path)
    second.append(
        request_id="req_1",
        event_type="test_event",
        actor="tester",
        role=Role.SYSTEM,
        payload={"index": 3},
    )

    assert second.verify()["valid"] is True
    assert second.verify()["events"] == 4


def test_editing_an_event_breaks_the_chain(tmp_path: Path) -> None:
    log = make_log(tmp_path)
    append_three(log)
    lines = log.path.read_text(encoding="utf-8").splitlines()
    event = json.loads(lines[1])
    event["payload"]["index"] = 99
    lines[1] = json.dumps(event, sort_keys=True, separators=(",", ":"))
    log.path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    report = log.verify()

    assert report["valid"] is False
    assert report["broken_at"] == 1
    assert "hash" in report["reason"]


def test_deleting_an_event_breaks_the_chain(tmp_path: Path) -> None:
    log = make_log(tmp_path)
    append_three(log)
    lines = log.path.read_text(encoding="utf-8").splitlines()
    log.path.write_text(lines[0] + "\n" + lines[2] + "\n", encoding="utf-8")

    report = log.verify()

    assert report["valid"] is False
    assert report["broken_at"] == 1
    assert "prev_hash" in report["reason"]


def test_invalid_json_is_reported_not_raised(tmp_path: Path) -> None:
    log = make_log(tmp_path)
    log.path.write_text("{not json}\n", encoding="utf-8")

    report = log.verify()

    assert report["valid"] is False
    assert report["broken_at"] == 0


def test_list_requests_summarizes_the_latest_events(tmp_path: Path) -> None:
    log = make_log(tmp_path)
    log.append(
        request_id="req_1",
        event_type="request_received",
        actor="maya@northstar.example",
        role=Role.EMPLOYEE,
        payload={"requester": "maya@northstar.example", "summary": "Broken chair"},
    )
    log.append(
        request_id="req_1",
        event_type="request_resolved",
        actor="system",
        role=Role.SYSTEM,
        payload={
            "resolution": {
                "status": "resolved",
                "action": "route_to_team",
                "route": "Facilities",
                "ticket_id": None,
            }
        },
    )

    summaries = log.list_requests()

    assert len(summaries) == 1
    summary = summaries[0]
    assert summary["requester"] == "maya@northstar.example"
    assert summary["status"] == "resolved"
    assert summary["action"] == "route_to_team"
    assert summary["event_count"] == 2
