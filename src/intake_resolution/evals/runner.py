"""Eval harness and metrics.

The runner executes the real LangGraph workflow, including the approval interrupt, and
an "eval oracle" reviewer approves the verified action. Metrics are computed from the
persisted workflow state, not from the model's raw text.
"""

from __future__ import annotations

import json
import re
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from ..audit import AuditLog
from ..config import Settings
from ..graph import WorkflowRuntime, build_graph
from ..llm import LLMProvider, build_provider
from ..models import (
    ExtractedRequest,
    PolicyDecision,
    Resolution,
    VerificationResult,
)
from ..policy import decide_policy
from ..tools import DemoTools, build_registry
from .dataset import EvalCase

STRUCTURED_FIELDS = ("requester", "category", "priority", "item", "application", "asset_id")
DEFAULT_THRESHOLDS = {
    "extraction_field_accuracy": 0.85,
    "policy_decision_accuracy": 0.85,
    "routing_accuracy": 0.85,
}


def _normalize(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip().lower()


def _eq(left: Any, right: Any) -> bool:
    return _normalize(left) == _normalize(right)


def _jaccard(left: str, right: str) -> float:
    def tokens(value: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]+", value.lower()))

    left_tokens = tokens(left)
    right_tokens = tokens(right)
    if not left_tokens and not right_tokens:
        return 1.0
    union = left_tokens | right_tokens
    if not union:
        return 1.0
    return len(left_tokens & right_tokens) / len(union)


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return round(sum(values) / len(values), 4)


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = int(round((percentile / 100.0) * (len(ordered) - 1)))
    return round(ordered[index], 2)


def sample_cases(cases: list[EvalCase], limit: int) -> list[EvalCase]:
    if limit >= len(cases) or limit <= 0:
        return cases
    step = len(cases) / limit
    return [cases[int(index * step)] for index in range(limit)]


def auto_review(payload: dict[str, Any]) -> dict[str, Any]:
    """Deterministic oracle reviewer used by the eval harness."""
    required = payload.get("required_role")
    role = required if required in {"reviewer", "admin"} else "reviewer"
    return {
        "decision": "approve",
        "reviewer": "eval-oracle",
        "role": role,
        "note": "Approved by the eval oracle.",
    }


def _failure_record(
    case: EvalCase,
    *,
    failure_types: list[str],
    extraction: ExtractedRequest,
    policy: PolicyDecision,
    resolution: Resolution,
    verification: VerificationResult,
    latency_ms: float,
) -> dict[str, Any]:
    return {
        "case_id": case.case_id,
        "failure_types": failure_types,
        "request_text": case.request_text,
        "requester_email": case.requester_email,
        "tags": case.tags,
        "gold": case.gold.model_dump(mode="json"),
        "expected": case.expected.model_dump(mode="json"),
        "predicted": extraction.model_dump(mode="json"),
        "actual_policy": policy.model_dump(mode="json"),
        "actual_action": resolution.action.value,
        "actual_route": resolution.route,
        "verification_overrides": verification.overrides,
        "latency_ms": round(latency_ms, 2),
    }


def evaluate_case(
    case: EvalCase,
    state: dict[str, Any],
    latency_ms: float,
    *,
    interrupted: bool,
) -> dict[str, Any]:
    extraction = ExtractedRequest.model_validate(state["extraction"])
    policy = PolicyDecision.model_validate(state["policy"])
    verification = VerificationResult.model_validate(state["verification"])
    resolution = Resolution.model_validate(state["resolution"])
    expected = case.expected
    gold = case.gold

    field_matches = {
        "requester": _eq(extraction.requester, gold.requester),
        "category": extraction.category == gold.category,
        "priority": extraction.priority == gold.priority,
        "item": _eq(extraction.item, gold.item),
        "application": _eq(extraction.application, gold.application),
        "asset_id": _eq(extraction.asset_id, gold.asset_id),
    }
    extraction_exact = all(field_matches.values())
    summary_overlap = round(_jaccard(extraction.summary, gold.summary), 4)

    policy_match = (
        policy.default_action == expected.default_action and policy.route == expected.route
    )
    routing_match = resolution.route == expected.route
    action_match = resolution.action == expected.default_action
    approval_match = (
        policy.requires_human == expected.requires_human
        and policy.approver_role == expected.approver_role
    )
    risk_match = policy.risk == expected.risk
    default_allowed = expected.default_action in policy.allowed_actions
    execution_ok = resolution.status != "error"
    fallback_ticket = resolution.status == "pending"

    failure_types: list[str] = []
    if not extraction_exact:
        failure_types.append("extraction")
    if not policy_match:
        failure_types.append("policy")
    if not routing_match:
        failure_types.append("routing")
    if not action_match:
        failure_types.append("action")
    if not approval_match:
        failure_types.append("approval")
    if not risk_match:
        failure_types.append("risk")
    if not execution_ok:
        failure_types.append("execution")

    llm_calls = state.get("llm_calls", [])
    cost = sum(float(call.get("cost_usd", 0.0)) for call in llm_calls)
    prompt_tokens = sum(int(call.get("prompt_tokens", 0)) for call in llm_calls)
    completion_tokens = sum(int(call.get("completion_tokens", 0)) for call in llm_calls)
    cost_is_estimate = any(bool(call.get("cost_is_estimate")) for call in llm_calls)

    result: dict[str, Any] = {
        "case_id": case.case_id,
        "category": gold.category.value,
        "priority": gold.priority.value,
        "field_matches": field_matches,
        "extraction_exact": extraction_exact,
        "summary_overlap": summary_overlap,
        "policy_match": policy_match,
        "routing_match": routing_match,
        "action_match": action_match,
        "approval_match": approval_match,
        "risk_match": risk_match,
        "default_allowed": default_allowed,
        "execution_ok": execution_ok,
        "fallback_ticket": fallback_ticket,
        "requires_human": policy.requires_human,
        "overrides": verification.overrides,
        "interrupted": interrupted,
        "status": resolution.status,
        "actual_action": resolution.action.value,
        "actual_route": resolution.route,
        "latency_ms": round(latency_ms, 2),
        "cost_usd": cost,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost_is_estimate": cost_is_estimate,
        "failure": None,
    }
    if failure_types:
        result["failure"] = _failure_record(
            case,
            failure_types=failure_types,
            extraction=extraction,
            policy=policy,
            resolution=resolution,
            verification=verification,
            latency_ms=latency_ms,
        )
    return result


def _group_metrics(results: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        groups.setdefault(str(result[key]), []).append(result)
    summary: dict[str, dict[str, Any]] = {}
    for name, group in sorted(groups.items()):
        summary[name] = {
            "count": len(group),
            "extraction_exact_match": _mean([r["extraction_exact"] for r in group]),
            "policy_decision_accuracy": _mean([r["policy_match"] for r in group]),
            "routing_accuracy": _mean([r["routing_match"] for r in group]),
            "action_accuracy": _mean([r["action_match"] for r in group]),
            "approval_requirement_accuracy": _mean([r["approval_match"] for r in group]),
            "risk_accuracy": _mean([r["risk_match"] for r in group]),
            "execution_success_rate": _mean([r["execution_ok"] for r in group]),
            "fallback_ticket_rate": _mean([r["fallback_ticket"] for r in group]),
        }
    return summary


def run_evals(
    cases: list[EvalCase],
    settings: Settings,
    *,
    provider: LLMProvider | None = None,
) -> dict[str, Any]:
    if not cases:
        raise ValueError("No eval cases to run.")

    provider = provider or build_provider(settings)
    started_at = datetime.now(UTC)
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="intake-evals-") as tmp:
        audit = AuditLog(Path(tmp) / "audit.jsonl", fsync=False)
        tools = DemoTools()
        runtime = WorkflowRuntime(
            provider=provider,
            settings=settings,
            audit=audit,
            registry=build_registry(tools),
        )
        graph = build_graph(runtime, MemorySaver())

        # Warm up graph/checkpointer so the first timed case is not an outlier.
        graph.invoke(
            {
                "request_id": "warmup",
                "requester_email": "warmup@example.com",
                "request_text": "My office chair is broken. No rush.",
                "submitted_role": "employee",
            },
            config={"configurable": {"thread_id": "warmup"}},
        )

        for case in cases:
            thread_id = f"eval-{case.case_id}-{uuid.uuid4().hex[:8]}"
            config = {"configurable": {"thread_id": thread_id}}
            initial = {
                "request_id": case.case_id,
                "requester_email": case.requester_email,
                "request_text": case.request_text,
                "submitted_role": "employee",
            }
            start = perf_counter()
            try:
                state = graph.invoke(initial, config=config)
                interrupted = "__interrupt__" in state
                if interrupted:
                    payload = state["__interrupt__"][0].value
                    state = graph.invoke(
                        Command(resume=auto_review(payload)),
                        config=config,
                    )
                latency_ms = (perf_counter() - start) * 1000
                results.append(evaluate_case(case, state, latency_ms, interrupted=interrupted))
            except Exception as exc:  # Keep the suite running and surface the error.
                latency_ms = (perf_counter() - start) * 1000
                results.append(
                    {
                        "case_id": case.case_id,
                        "category": case.gold.category.value,
                        "priority": case.gold.priority.value,
                        "field_matches": dict.fromkeys(STRUCTURED_FIELDS, False),
                        "extraction_exact": False,
                        "summary_overlap": 0.0,
                        "policy_match": False,
                        "routing_match": False,
                        "action_match": False,
                        "approval_match": False,
                        "risk_match": False,
                        "default_allowed": False,
                        "execution_ok": False,
                        "fallback_ticket": False,
                        "requires_human": False,
                        "overrides": [],
                        "interrupted": False,
                        "status": "error",
                        "actual_action": "",
                        "actual_route": "",
                        "latency_ms": round(latency_ms, 2),
                        "cost_usd": 0.0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "cost_is_estimate": False,
                        "failure": {
                            "case_id": case.case_id,
                            "failure_types": ["runtime_error"],
                            "request_text": case.request_text,
                            "requester_email": case.requester_email,
                            "tags": case.tags,
                            "gold": case.gold.model_dump(mode="json"),
                            "expected": case.expected.model_dump(mode="json"),
                            "error": f"{type(exc).__name__}: {exc}",
                        },
                    }
                )

    field_accuracy = {
        field: _mean([r["field_matches"][field] for r in results]) for field in STRUCTURED_FIELDS
    }
    latencies = [float(r["latency_ms"]) for r in results]
    total_cost = sum(float(r["cost_usd"]) for r in results)
    total_prompt = sum(int(r["prompt_tokens"]) for r in results)
    total_completion = sum(int(r["completion_tokens"]) for r in results)
    cost_is_estimate = any(bool(r["cost_is_estimate"]) for r in results)
    failures = [r["failure"] for r in results if r.get("failure")]

    policy_sanity = _mean(
        [
            1.0
            if decide_policy(case.gold, settings).model_dump(mode="json")
            == case.expected.model_dump(mode="json")
            else 0.0
            for case in cases
        ]
    )

    report: dict[str, Any] = {
        "generated_at": started_at.isoformat(),
        "provider": provider.name,
        "model": provider.model,
        "n_cases": len(results),
        "n_failures": len(failures),
        "field_accuracy": field_accuracy,
        "by_category": _group_metrics(results, "category"),
        "by_priority": _group_metrics(results, "priority"),
        "failures": failures,
        "metrics": {
            "extraction_field_accuracy": _mean(list(field_accuracy.values())),
            "extraction_exact_match": _mean([r["extraction_exact"] for r in results]),
            "summary_overlap": _mean([r["summary_overlap"] for r in results]),
            "policy_decision_accuracy": _mean([r["policy_match"] for r in results]),
            "routing_accuracy": _mean([r["routing_match"] for r in results]),
            "action_accuracy": _mean([r["action_match"] for r in results]),
            "approval_requirement_accuracy": _mean([r["approval_match"] for r in results]),
            "risk_accuracy": _mean([r["risk_match"] for r in results]),
            "verification_override_rate": _mean([bool(r["overrides"]) for r in results]),
            "execution_success_rate": _mean([r["execution_ok"] for r in results]),
            "fallback_ticket_rate": _mean([r["fallback_ticket"] for r in results]),
            "auto_resolution_rate": _mean([not r["requires_human"] for r in results]),
            "human_review_rate": _mean([r["requires_human"] for r in results]),
            "p50_latency_ms": _percentile(latencies, 50),
            "p95_latency_ms": _percentile(latencies, 95),
            "p99_latency_ms": _percentile(latencies, 99),
            "mean_latency_ms": round(sum(latencies) / len(latencies), 2),
            "cost_per_request_usd": round(total_cost / len(results), 6),
            "total_cost_usd": round(total_cost, 6),
            "total_prompt_tokens": total_prompt,
            "total_completion_tokens": total_completion,
            "policy_engine_sanity": policy_sanity,
        },
        "cost_note": (
            "Estimated from token counts using the configured price table."
            if cost_is_estimate
            else "Computed from provider token usage and the configured price table."
        ),
    }
    return report


def write_report(report: dict[str, Any], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def check_thresholds(report: dict[str, Any], thresholds: dict[str, float]) -> list[str]:
    problems: list[str] = []
    metrics = report.get("metrics", {})
    for key, minimum in thresholds.items():
        value = float(metrics.get(key, 0.0))
        if value < minimum:
            problems.append(f"{key}={value:.4f} is below {minimum:.2f}")
    return problems


def print_summary(report: dict[str, Any]) -> None:
    metrics = report["metrics"]
    print("")
    print(f"Provider : {report['provider']} / {report['model']}")
    print(f"Cases    : {report['n_cases']}   Failures: {report['n_failures']}")
    print("")
    print(f"Extraction field accuracy : {metrics['extraction_field_accuracy']:.1%}")
    print(f"Extraction exact match    : {metrics['extraction_exact_match']:.1%}")
    print(f"Policy decision accuracy  : {metrics['policy_decision_accuracy']:.1%}")
    print(f"Correct routing rate      : {metrics['routing_accuracy']:.1%}")
    print(f"Correct action rate       : {metrics['action_accuracy']:.1%}")
    print(f"Approval gate accuracy    : {metrics['approval_requirement_accuracy']:.1%}")
    print(f"Risk accuracy             : {metrics['risk_accuracy']:.1%}")
    print(f"Verification override rate: {metrics['verification_override_rate']:.1%}")
    print(f"Execution success rate    : {metrics['execution_success_rate']:.1%}")
    print(f"Fallback ticket rate      : {metrics['fallback_ticket_rate']:.1%}")
    print(f"Auto-resolution rate      : {metrics['auto_resolution_rate']:.1%}")
    print("")
    print(f"P50 latency               : {metrics['p50_latency_ms']:.1f} ms")
    print(f"P95 latency               : {metrics['p95_latency_ms']:.1f} ms")
    print(f"P99 latency               : {metrics['p99_latency_ms']:.1f} ms")
    print(f"Cost / request            : ${metrics['cost_per_request_usd']:.6f}")
    print(f"Total cost                : ${metrics['total_cost_usd']:.6f}")
    print(f"Policy engine sanity      : {metrics['policy_engine_sanity']:.1%}")
    print("")


def summarize_failures(report: dict[str, Any], limit: int = 10) -> list[str]:
    lines: list[str] = []
    for failure in report.get("failures", [])[:limit]:
        lines.append(
            f"- {failure['case_id']} [{', '.join(failure['failure_types'])}] "
            f"{failure.get('request_text', '')[:90]}"
        )
    if len(report.get("failures", [])) > limit:
        lines.append(f"- ... {len(report['failures']) - limit} more")
    return lines
