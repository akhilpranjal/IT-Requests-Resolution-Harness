"""FastAPI app.

Role enforcement happens at the API boundary (``X-Role``) and again inside the tool
registry. The API is a demo-friendly stand-in for SSO/JWT authentication.

The service is created in the FastAPI lifespan, not at import time, so importing the
module never opens the audit log or the SQLite checkpointer.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ValidationError, field_validator

from . import __version__
from .config import Settings
from .models import EMAIL_RE, Action, ApprovalDecision, Role
from .service import (
    ApprovalNotAllowed,
    NotFoundError,
    WorkflowError,
    WorkflowOutcome,
    WorkflowService,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML = STATIC_DIR / "index.html"


class SubmitRequest(BaseModel):
    requester_email: str = Field(min_length=3, max_length=320)
    text: str = Field(min_length=1, max_length=4000)

    @field_validator("requester_email")
    @classmethod
    def _email_like(cls, value: str) -> str:
        value = value.strip().lower()
        if not EMAIL_RE.fullmatch(value):
            raise ValueError("requester_email must be an email address")
        return value

    @field_validator("text")
    @classmethod
    def _text_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("text must not be blank")
        return value


class ApprovalRequest(BaseModel):
    decision: Literal["approve", "edit", "reject"]
    action: Action | None = None
    note: str | None = Field(default=None, max_length=1000)
    reviewer: str = Field(default="reviewer", min_length=1, max_length=120)


def _parse_role(raw: str) -> Role:
    try:
        role = Role(raw.strip().lower())
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid X-Role header: {raw!r}. Use employee, reviewer or admin.",
        ) from exc
    if role is Role.SYSTEM:
        raise HTTPException(status_code=400, detail="The system role cannot be used from the API.")
    return role


def get_role(x_role: str = Header(default="employee", alias="X-Role")) -> Role:
    return _parse_role(x_role)


def require_reviewer(role: Role = Depends(get_role)) -> Role:
    if role not in {Role.REVIEWER, Role.ADMIN}:
        raise HTTPException(status_code=403, detail="Reviewer or admin role required.")
    return role


def require_admin(role: Role = Depends(get_role)) -> Role:
    if role is not Role.ADMIN:
        raise HTTPException(status_code=403, detail="Admin role required.")
    return role


def get_service(request: Request) -> WorkflowService:
    return request.app.state.service


def _outcome_dict(outcome: WorkflowOutcome) -> dict:
    return {
        "request_id": outcome.request_id,
        "status": outcome.status,
        "state": outcome.state,
        "interrupt": outcome.interrupt,
    }


def create_app(service: WorkflowService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owned = service is None
        svc = service or WorkflowService(Settings.from_env())
        app.state.service = svc
        try:
            yield
        finally:
            if owned:
                svc.close()

    app = FastAPI(
        title="Intake to Resolution",
        version=__version__,
        description=(
            "A verified, human-in-the-loop agent workflow. The model extracts and "
            "proposes; code enforces policy, permissions, approvals and audit."
        ),
        lifespan=lifespan,
    )

    @app.get("/healthz")
    def healthz(svc: WorkflowService = Depends(get_service)) -> dict:
        return {
            "status": "ok",
            "provider": svc.provider.name,
            "model": svc.provider.model,
            "version": __version__,
        }

    @app.get("/")
    def index() -> FileResponse:
        if not INDEX_HTML.exists():
            raise HTTPException(status_code=500, detail="Static UI is missing.")
        return FileResponse(INDEX_HTML, media_type="text/html")

    @app.get("/demo/samples")
    def demo_samples(svc: WorkflowService = Depends(get_service)) -> dict:
        return {"samples": svc.demo_samples()}

    @app.post("/requests")
    def submit(
        payload: SubmitRequest,
        response: Response,
        role: Role = Depends(get_role),
        svc: WorkflowService = Depends(get_service),
    ) -> dict:
        try:
            outcome = svc.submit(
                requester_email=payload.requester_email,
                text=payload.text,
                role=role,
            )
        except WorkflowError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        if outcome.status == "pending_approval":
            response.status_code = 202
        return _outcome_dict(outcome)

    @app.get("/requests")
    def list_requests(
        limit: int = Query(default=50, ge=1, le=200),
        role: Role = Depends(get_role),
        svc: WorkflowService = Depends(get_service),
    ) -> dict:
        return {"requests": svc.list_requests(limit=limit)}

    @app.get("/requests/{request_id}")
    def get_request(
        request_id: str,
        role: Role = Depends(get_role),
        svc: WorkflowService = Depends(get_service),
    ) -> dict:
        try:
            outcome = svc.get(request_id)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return _outcome_dict(outcome)

    @app.post("/requests/{request_id}/approval")
    def approve(
        request_id: str,
        payload: ApprovalRequest,
        response: Response,
        role: Role = Depends(require_reviewer),
        svc: WorkflowService = Depends(get_service),
    ) -> dict:
        try:
            decision = ApprovalDecision(
                decision=payload.decision,
                action=payload.action,
                note=payload.note,
                reviewer=payload.reviewer or "reviewer",
                role=role,
            )
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        try:
            outcome = svc.resume(request_id, decision)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ApprovalNotAllowed as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except WorkflowError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if outcome.status == "pending_approval":
            response.status_code = 202
        return _outcome_dict(outcome)

    @app.get("/audit/verify")
    def verify_audit(
        role: Role = Depends(get_role),
        svc: WorkflowService = Depends(get_service),
    ) -> dict:
        return svc.verify_audit()

    @app.get("/audit/{request_id}")
    def audit_for(
        request_id: str,
        role: Role = Depends(get_role),
        svc: WorkflowService = Depends(get_service),
    ) -> dict:
        events = svc.audit_for(request_id)
        if not events:
            raise HTTPException(status_code=404, detail="No audit events for that request.")
        return {"request_id": request_id, "events": events}

    @app.get("/tools")
    def tools(
        role: Role = Depends(get_role),
        svc: WorkflowService = Depends(get_service),
    ) -> dict:
        return svc.tools_info()

    @app.get("/evals/report")
    def eval_report(
        role: Role = Depends(get_role),
        svc: WorkflowService = Depends(get_service),
    ) -> dict:
        try:
            return svc.get_eval_report()
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/evals/run")
    def run_evals(
        limit: int | None = Query(default=None, ge=1, le=500),
        promote_failures: bool = Query(default=False),
        role: Role = Depends(require_admin),
        svc: WorkflowService = Depends(get_service),
    ) -> dict:
        try:
            return svc.run_evals(limit=limit, promote_failures=promote_failures)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Eval run failed: {exc}") from exc

    return app


app = create_app()
