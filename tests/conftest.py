"""Shared pytest fixtures.

Every test gets an isolated data directory and an in-memory checkpointer, so the
suite never touches the runtime audit log or the committed eval artifacts.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from intake_resolution.config import Settings
from intake_resolution.graph import memory_checkpointer
from intake_resolution.service import WorkflowService

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path,
        audit_path=tmp_path / "audit.jsonl",
        checkpoint_path=Path(":memory:"),
        eval_cases_path=REPO_ROOT / "data" / "eval_cases.jsonl",
        regressions_path=tmp_path / "regressions.jsonl",
        eval_report_path=tmp_path / "eval_report.json",
    )


@pytest.fixture
def service(settings: Settings) -> WorkflowService:
    svc = WorkflowService(settings, checkpointer=memory_checkpointer())
    yield svc
    svc.close()
