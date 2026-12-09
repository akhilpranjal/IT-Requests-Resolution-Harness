"""The eval harness executes the real graph and produces reportable metrics."""

from __future__ import annotations

from pathlib import Path

from intake_resolution.config import Settings
from intake_resolution.evals.dataset import combine_cases, load_cases
from intake_resolution.evals.regressions import RegressionStore
from intake_resolution.evals.runner import (
    check_thresholds,
    run_evals,
    sample_cases,
    write_report,
)


def test_committed_dataset_has_at_least_100_labeled_cases(settings: Settings) -> None:
    cases = load_cases(settings.eval_cases_path)

    assert len(cases) >= 100
    assert len({case.case_id for case in cases}) == len(cases)
    assert {case.gold.category for case in cases}
    assert {case.gold.priority for case in cases}


def test_eval_subset_runs_the_real_graph(settings: Settings) -> None:
    cases = sample_cases(load_cases(settings.eval_cases_path), 20)

    report = run_evals(cases, settings)

    assert report["n_cases"] == 20
    assert report["provider"] == "mock"
    assert report["metrics"]["policy_engine_sanity"] == 1.0
    assert 0.0 <= report["metrics"]["policy_decision_accuracy"] <= 1.0
    assert 0.0 <= report["metrics"]["routing_accuracy"] <= 1.0
    assert report["metrics"]["p95_latency_ms"] >= report["metrics"]["p50_latency_ms"]
    assert report["metrics"]["cost_per_request_usd"] > 0
    assert 0.0 <= report["metrics"]["execution_success_rate"] <= 1.0
    assert 0.0 <= report["metrics"]["fallback_ticket_rate"] <= 1.0
    assert all(result["status"] != "error" for result in report["failures"])


def test_eval_report_can_be_written_and_thresholds_checked(
    settings: Settings, tmp_path: Path
) -> None:
    report = run_evals(sample_cases(load_cases(settings.eval_cases_path), 5), settings)
    path = tmp_path / "report.json"
    write_report(report, path)

    assert path.exists()
    assert (
        check_thresholds(
            report,
            {
                "extraction_field_accuracy": 0.5,
                "policy_decision_accuracy": 0.5,
                "routing_accuracy": 0.5,
            },
        )
        == []
    )
    assert check_thresholds(report, {"policy_decision_accuracy": 1.01})


def test_regression_store_promotes_a_failure_once(settings: Settings) -> None:
    case = load_cases(settings.eval_cases_path)[0]
    failure = {
        "case_id": "case-regression-1",
        "failure_types": ["extraction"],
        "request_text": case.request_text,
        "requester_email": case.requester_email,
        "tags": case.tags,
        "gold": case.gold.model_dump(mode="json"),
        "expected": case.expected.model_dump(mode="json"),
    }
    store = RegressionStore(settings.regressions_path)

    assert store.promote([failure]) == 1
    assert store.promote([failure]) == 0
    assert store.count() == 1

    promoted = store.load()[0]
    assert promoted.case_id == "case-regression-1"
    assert "Regression promoted" in (promoted.notes or "")


def test_combine_cases_deduplicates_by_case_id(settings: Settings) -> None:
    base = load_cases(settings.eval_cases_path)[:3]
    promoted = base[0].model_copy(update={"notes": "regression override"})

    combined = combine_cases(base, [promoted])

    assert len(combined) == 3
    assert combined[0].notes == "regression override"
