"""API boundary tests: roles, validation, approval and eval endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from intake_resolution.api import create_app
from intake_resolution.service import WorkflowService


def client(service: WorkflowService) -> TestClient:
    return TestClient(create_app(service))


def test_health_and_ui(service: WorkflowService) -> None:
    with client(service) as http:
        health = http.get("/healthz")
        index = http.get("/")

    assert health.status_code == 200
    assert health.json()["provider"] == "mock"
    assert index.status_code == 200
    assert "Intake" in index.text
    assert "<script" in index.text


def test_submit_returns_202_when_approval_is_required(service: WorkflowService) -> None:
    with client(service) as http:
        response = http.post(
            "/requests",
            json={
                "requester_email": "leo@northstar.example",
                "text": "My VPN keeps dropping. This is blocking my work.",
            },
        )

    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "pending_approval"
    assert body["interrupt"]["required_role"] == "reviewer"


def test_submit_rejects_a_non_email_requester(service: WorkflowService) -> None:
    with client(service) as http:
        response = http.post(
            "/requests",
            json={"requester_email": "not-an-email", "text": "Help"},
        )

    assert response.status_code == 422


def test_submit_rejects_blank_text_and_whitespace_email(service: WorkflowService) -> None:
    with client(service) as http:
        blank_text = http.post(
            "/requests",
            json={"requester_email": "maya@northstar.example", "text": "   "},
        )
        whitespace_email = http.post(
            "/requests",
            json={"requester_email": "  ", "text": "Help"},
        )

    assert blank_text.status_code == 422
    assert whitespace_email.status_code == 422


def test_read_endpoints_validate_the_role_header(service: WorkflowService) -> None:
    with client(service) as http:
        assert http.get("/requests", headers={"X-Role": "root"}).status_code == 400
        assert http.get("/requests", headers={"X-Role": "system"}).status_code == 400
        assert http.get("/tools", headers={"X-Role": "admin"}).status_code == 200


def test_unknown_role_header_is_rejected(service: WorkflowService) -> None:
    with client(service) as http:
        response = http.post(
            "/requests",
            json={"requester_email": "maya@northstar.example", "text": "Help"},
            headers={"X-Role": "root"},
        )

    assert response.status_code == 400


def test_system_role_cannot_be_used_from_the_api(service: WorkflowService) -> None:
    with client(service) as http:
        response = http.post(
            "/requests",
            json={"requester_email": "maya@northstar.example", "text": "Help"},
            headers={"X-Role": "system"},
        )

    assert response.status_code == 400


def test_employee_cannot_approve(service: WorkflowService) -> None:
    with client(service) as http:
        submitted = http.post(
            "/requests",
            json={
                "requester_email": "leo@northstar.example",
                "text": "My VPN keeps dropping. This is blocking my work.",
            },
        ).json()
        response = http.post(
            f"/requests/{submitted['request_id']}/approval",
            json={"decision": "approve"},
            headers={"X-Role": "employee"},
        )

    assert response.status_code == 403


def test_reviewer_cannot_approve_an_admin_request_via_api(service: WorkflowService) -> None:
    with client(service) as http:
        submitted = http.post(
            "/requests",
            json={
                "requester_email": "ada@northstar.example",
                "text": "My laptop was stolen at the airport. It has customer data on it.",
            },
        ).json()
        response = http.post(
            f"/requests/{submitted['request_id']}/approval",
            json={"decision": "approve"},
            headers={"X-Role": "reviewer"},
        )

    assert response.status_code == 403


def test_reviewer_can_approve_and_the_request_resolves(service: WorkflowService) -> None:
    with client(service) as http:
        submitted = http.post(
            "/requests",
            json={
                "requester_email": "leo@northstar.example",
                "text": "My VPN keeps dropping. This is blocking my work.",
            },
        ).json()
        response = http.post(
            f"/requests/{submitted['request_id']}/approval",
            json={"decision": "approve", "reviewer": "sam.reviewer"},
            headers={"X-Role": "reviewer"},
        )
        fetched = http.get(f"/requests/{submitted['request_id']}").json()
        audit = http.get(f"/audit/{submitted['request_id']}").json()

    assert response.status_code == 200
    assert response.json()["status"] == "resolved"
    assert fetched["status"] == "resolved"
    assert fetched["state"]["resolution"]["action"] == "reset_vpn"
    assert audit["events"]


def test_edit_requires_an_action(service: WorkflowService) -> None:
    with client(service) as http:
        submitted = http.post(
            "/requests",
            json={
                "requester_email": "leo@northstar.example",
                "text": "My VPN keeps dropping. This is blocking my work.",
            },
        ).json()
        response = http.post(
            f"/requests/{submitted['request_id']}/approval",
            json={"decision": "edit"},
            headers={"X-Role": "reviewer"},
        )

    assert response.status_code == 422


def test_blank_reviewer_is_rejected(service: WorkflowService) -> None:
    with client(service) as http:
        submitted = http.post(
            "/requests",
            json={
                "requester_email": "leo@northstar.example",
                "text": "My VPN keeps dropping. This is blocking my work.",
            },
        ).json()
        response = http.post(
            f"/requests/{submitted['request_id']}/approval",
            json={"decision": "approve", "reviewer": "   "},
            headers={"X-Role": "reviewer"},
        )

    assert response.status_code == 422


def test_missing_request_is_404(service: WorkflowService) -> None:
    with client(service) as http:
        assert http.get("/requests/req_missing").status_code == 404
        assert http.get("/audit/req_missing").status_code == 404


def test_eval_run_requires_admin(service: WorkflowService) -> None:
    with client(service) as http:
        assert http.post("/evals/run", headers={"X-Role": "reviewer"}).status_code == 403


def test_eval_run_and_report_for_admin(service: WorkflowService) -> None:
    with client(service) as http:
        run = http.post("/evals/run?limit=3", headers={"X-Role": "admin"})
        report = http.get("/evals/report")

    assert run.status_code == 200
    assert run.json()["n_cases"] == 3
    assert report.status_code == 200
    assert report.json()["n_cases"] == 3


def test_tools_endpoint_exposes_the_permission_matrix(service: WorkflowService) -> None:
    with client(service) as http:
        body = http.get("/tools").json()

    assert body["matrix"]["escalate_to_security"]["admin"] is True
    assert body["matrix"]["escalate_to_security"]["reviewer"] is False
