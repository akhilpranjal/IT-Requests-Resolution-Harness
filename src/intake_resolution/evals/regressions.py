"""Failure-to-test loop.

Every eval failure can be promoted into a persistent regression case. The next eval
run merges these cases into the base dataset, so a fixed bug stays fixed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..models import ExtractedRequest, PolicyDecision
from .dataset import EvalCase


class RegressionStore:
    def __init__(self, path: Path):
        self.path = Path(path)

    def load(self) -> list[EvalCase]:
        if not self.path.exists():
            return []
        cases: list[EvalCase] = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    cases.append(EvalCase.model_validate_json(line))
        return cases

    def save(self, cases: list[EvalCase]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as handle:
            for case in cases:
                handle.write(case.model_dump_json() + "\n")

    def promote(self, failures: list[dict[str, Any]]) -> int:
        existing = {case.case_id: case for case in self.load()}
        added = 0
        for failure in failures:
            case_id = str(failure.get("case_id", "")).strip()
            if not case_id or case_id in existing:
                continue
            try:
                case = EvalCase(
                    case_id=case_id,
                    request_text=str(failure["request_text"]),
                    requester_email=str(failure["requester_email"]),
                    gold=ExtractedRequest.model_validate(failure["gold"]),
                    expected=PolicyDecision.model_validate(failure["expected"]),
                    tags=list(failure.get("tags", [])),
                    notes=(
                        "Regression promoted from eval failure: "
                        + ", ".join(failure.get("failure_types", []))
                    ),
                )
            except (KeyError, ValueError):
                continue
            existing[case_id] = case
            added += 1
        if added:
            self.save(list(existing.values()))
        return added

    def count(self) -> int:
        return len(self.load())
