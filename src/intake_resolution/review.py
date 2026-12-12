"""Shared storage for observed requests and human-reviewed eval cases."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import Settings
from .evals.dataset import EvalCase
from .models import ExtractedRequest
from .policy import decide_policy

if TYPE_CHECKING:
    from .service import WorkflowOutcome


class ReviewError(RuntimeError):
    """A review could not be recorded."""


class ReviewNotFoundError(ReviewError):
    """The request to review does not exist."""


class ReviewStore:
    """SQLite-backed request queue shared by app sessions and evaluation runs."""

    def __init__(self, path: Path, settings: Settings):
        self.path = Path(path)
        self.settings = settings
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = self._connect()
        try:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS observed_requests (
                    request_id TEXT PRIMARY KEY,
                    submitted_at TEXT NOT NULL,
                    requester_email TEXT NOT NULL,
                    request_text TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    status TEXT NOT NULL,
                    outcome_json TEXT NOT NULL,
                    review_status TEXT NOT NULL DEFAULT 'pending',
                    reviewer_email TEXT,
                    reviewed_at TEXT
                );
                CREATE INDEX IF NOT EXISTS observed_requests_review_idx
                    ON observed_requests(review_status, submitted_at);
                CREATE TABLE IF NOT EXISTS reviewed_eval_cases (
                    case_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL UNIQUE
                        REFERENCES observed_requests(request_id),
                    case_json TEXT NOT NULL,
                    reviewer_email TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
        finally:
            connection.close()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def record_request(
        self,
        outcome: WorkflowOutcome,
        *,
        requester_email: str,
        request_text: str,
        provider: str,
        model: str,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        payload = json.dumps(
            {"status": outcome.status, "state": outcome.state, "interrupt": outcome.interrupt},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        connection = self._connect()
        try:
            with connection:
                connection.execute(
                    """
                    INSERT INTO observed_requests (
                        request_id, submitted_at, requester_email, request_text,
                        provider, model, status, outcome_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(request_id) DO UPDATE SET
                        status = excluded.status,
                        outcome_json = excluded.outcome_json,
                        provider = excluded.provider,
                        model = excluded.model
                    """,
                    (
                        outcome.request_id,
                        now,
                        requester_email,
                        request_text,
                        provider,
                        model,
                        outcome.status,
                        payload,
                    ),
                )
        finally:
            connection.close()

    def pending_requests(self, limit: int = 100) -> list[dict[str, Any]]:
        connection = self._connect()
        try:
            rows = connection.execute(
                """
                SELECT request_id, submitted_at, requester_email, request_text,
                       provider, model, status, outcome_json
                FROM observed_requests
                WHERE review_status = 'pending'
                ORDER BY submitted_at DESC
                LIMIT ?
                """,
                (max(1, min(limit, 500)),),
            ).fetchall()
        finally:
            connection.close()
        return [
            {
                "request_id": row["request_id"],
                "submitted_at": row["submitted_at"],
                "requester_email": row["requester_email"],
                "request_text": row["request_text"],
                "provider": row["provider"],
                "model": row["model"],
                "status": row["status"],
                **json.loads(row["outcome_json"]),
            }
            for row in rows
        ]

    def review_request(
        self,
        request_id: str,
        *,
        reviewer_email: str,
        gold: ExtractedRequest | None,
    ) -> EvalCase | None:
        connection = self._connect()
        try:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    """
                    SELECT requester_email, request_text, review_status
                    FROM observed_requests WHERE request_id = ?
                    """,
                    (request_id,),
                ).fetchone()
                if row is None:
                    raise ReviewNotFoundError(f"Request '{request_id}' was not found.")
                if row["review_status"] != "pending":
                    raise ReviewError(f"Request '{request_id}' has already been reviewed.")

                case: EvalCase | None = None
                review_status = "reviewed_no_case"
                if gold is not None:
                    if gold.requester != row["requester_email"]:
                        raise ReviewError(
                            "The reviewed requester must match the submitted request."
                        )
                    case = EvalCase(
                        case_id=f"real-{request_id}",
                        request_text=row["request_text"],
                        requester_email=row["requester_email"],
                        gold=gold,
                        expected=decide_policy(gold, self.settings),
                        tags=["reviewed-real-world"],
                        notes=f"Human-reviewed by {reviewer_email}.",
                    )
                    connection.execute(
                        """
                        INSERT INTO reviewed_eval_cases (
                            case_id, request_id, case_json, reviewer_email, created_at
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            case.case_id,
                            request_id,
                            case.model_dump_json(),
                            reviewer_email,
                            datetime.now(UTC).isoformat(),
                        ),
                    )
                    review_status = "added_to_evals"

                connection.execute(
                    """
                    UPDATE observed_requests
                    SET review_status = ?, reviewer_email = ?, reviewed_at = ?
                    WHERE request_id = ?
                    """,
                    (
                        review_status,
                        reviewer_email,
                        datetime.now(UTC).isoformat(),
                        request_id,
                    ),
                )
                return case
        finally:
            connection.close()

    def eval_cases(self) -> list[EvalCase]:
        if not self.path.exists():
            return []
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT case_json FROM reviewed_eval_cases ORDER BY created_at, case_id"
            ).fetchall()
        finally:
            connection.close()
        return [EvalCase.model_validate_json(row["case_json"]) for row in rows]

    def reviewed_requests(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        connection = self._connect()
        try:
            rows = connection.execute(
                """
                SELECT observed_requests.request_id, observed_requests.submitted_at,
                       observed_requests.requester_email, observed_requests.request_text,
                       observed_requests.provider, observed_requests.model,
                       observed_requests.outcome_json, observed_requests.reviewer_email,
                       observed_requests.reviewed_at, reviewed_eval_cases.case_json
                FROM observed_requests
                JOIN reviewed_eval_cases USING (request_id)
                ORDER BY observed_requests.reviewed_at DESC, observed_requests.request_id
                """
            ).fetchall()
        finally:
            connection.close()

        reviewed: list[dict[str, Any]] = []
        for row in rows:
            case = EvalCase.model_validate_json(row["case_json"])
            outcome = json.loads(row["outcome_json"])
            state = outcome.get("state", {})
            reviewed.append(
                {
                    "request_id": row["request_id"],
                    "submitted_at": row["submitted_at"],
                    "requester_email": row["requester_email"],
                    "request_text": row["request_text"],
                    "provider": row["provider"],
                    "model": row["model"],
                    "reviewer_email": row["reviewer_email"],
                    "reviewed_at": row["reviewed_at"],
                    "predicted": state.get("extraction", {}),
                    "case": case,
                }
            )
        return reviewed


def load_evaluation_cases(settings: Settings) -> list[EvalCase]:
    """Load the synthetic baseline plus all human-reviewed production cases."""
    from .evals.dataset import combine_cases, load_cases

    cases = load_cases(settings.eval_cases_path)
    if settings.review_db_path.exists():
        reviewed = ReviewStore(settings.review_db_path, settings).eval_cases()
        return combine_cases(cases, reviewed)
    return cases
