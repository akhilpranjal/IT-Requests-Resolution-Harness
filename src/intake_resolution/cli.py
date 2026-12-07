"""Command-line interface.

python -m intake_resolution.cli serve
python -m intake_resolution.cli demo
python -m intake_resolution.cli generate-dataset
python -m intake_resolution.cli evals --promote-failures
python -m intake_resolution.cli submit --text "..." --email ...
python -m intake_resolution.cli resume --request-id ... --approve --role reviewer
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

from .audit import AuditLog
from .config import Settings
from .evals.dataset import combine_cases, dataset_stats, generate_cases, load_cases, save_cases
from .evals.regressions import RegressionStore
from .evals.runner import (
    check_thresholds,
    print_summary,
    run_evals,
    summarize_failures,
    write_report,
)
from .graph import memory_checkpointer
from .models import Action, ApprovalDecision, Role
from .service import WorkflowOutcome, WorkflowService
from .tools import DemoTools, build_registry

DEFAULT_THRESHOLDS = {
    "extraction_field_accuracy": 0.85,
    "policy_decision_accuracy": 0.85,
    "routing_accuracy": 0.85,
}


def _settings(args: argparse.Namespace) -> Settings:
    settings = Settings.from_env()
    updates = {}
    provider = getattr(args, "provider", None)
    model = getattr(args, "model", None)
    if provider:
        updates["llm_provider"] = provider
    if model:
        updates["llm_model"] = model
    return replace(settings, **updates) if updates else settings


def _print_outcome(outcome: WorkflowOutcome) -> None:
    state = outcome.state
    print("")
    print(f"Request : {outcome.request_id}")
    print(f"Status  : {outcome.status}")

    extraction = state.get("extraction")
    if extraction:
        print(
            "Extracted: "
            f"{extraction.get('category')} / {extraction.get('priority')} / "
            f"confidence {extraction.get('confidence')}"
        )
        print(
            f"           item={extraction.get('item')} app={extraction.get('application')} "
            f"asset={extraction.get('asset_id')}"
        )

    policy = state.get("policy")
    if policy:
        print(
            f"Policy  : route={policy.get('route')} risk={policy.get('risk')} "
            f"approver={policy.get('approver_role')} default={policy.get('default_action')}"
        )
        print(f"          allowed={', '.join(policy.get('allowed_actions', []))}")

    proposal = state.get("proposal")
    if proposal:
        print(f"Proposal: {proposal.get('action')} (confidence {proposal.get('confidence')})")
        print(f"          {proposal.get('rationale')}")

    verification = state.get("verification")
    if verification:
        print(
            f"Verified: final={verification.get('final_action')} accepted={verification.get('accepted')}"
        )
        for override in verification.get("overrides", []):
            print(f"          override: {override}")

    if outcome.interrupt:
        print("")
        print("Approval required:")
        print(json.dumps(outcome.interrupt, indent=2, ensure_ascii=False))

    resolution = state.get("resolution")
    if resolution:
        print("")
        print(f"Resolution: {resolution.get('status')} / {resolution.get('action')}")
        print(f"            {resolution.get('message')}")
        if resolution.get("ticket_id"):
            print(f"            ticket={resolution.get('ticket_id')}")


def _run_serve(args: argparse.Namespace) -> int:
    import uvicorn

    settings = _settings(args)
    os.environ.setdefault("LLM_PROVIDER", settings.llm_provider)
    os.environ.setdefault("LLM_MODEL", settings.llm_model)
    host = args.host or settings.host
    port = args.port or settings.port
    print(f"Serving on http://{host}:{port} (provider={settings.llm_provider})")
    uvicorn.run(
        "intake_resolution.api:app",
        host=host,
        port=port,
        reload=bool(args.reload),
    )
    return 0


def _run_generate_dataset(args: argparse.Namespace) -> int:
    settings = Settings()
    cases = generate_cases(count=args.count, seed=args.seed, settings=settings)
    output = Path(args.out) if args.out else settings.eval_cases_path
    save_cases(cases, output)
    stats = dataset_stats(cases)
    print(f"Wrote {len(cases)} cases to {output}")
    print(f"Categories: {json.dumps(stats['category'], sort_keys=True)}")
    print(f"Priorities: {json.dumps(stats['priority'], sort_keys=True)}")
    return 0


def _run_evals(args: argparse.Namespace) -> int:
    settings = _settings(args)
    base_cases = load_cases(settings.eval_cases_path)
    store = RegressionStore(settings.regressions_path)
    regressions = store.load()
    cases = combine_cases(base_cases, regressions)
    if args.limit:
        from .evals.runner import sample_cases

        cases = sample_cases(cases, args.limit)
    print(f"Running {len(cases)} cases ({len(regressions)} regression cases included)...")
    report = run_evals(cases, settings)
    if args.promote_failures:
        promoted = store.promote(report["failures"])
        report["regressions_promoted"] = promoted
        print(f"Promoted {promoted} new regression case(s).")
    output = Path(args.out) if args.out else settings.eval_report_path
    write_report(report, output)
    print_summary(report)
    if report["failures"]:
        print("Failures:")
        for line in summarize_failures(report):
            print(line)
        print("")
    print(f"Report written to {output}")
    if args.strict:
        problems = check_thresholds(report, DEFAULT_THRESHOLDS)
        if problems:
            print("Strict thresholds failed:")
            for problem in problems:
                print(f"  - {problem}")
            return 1
        print("Strict thresholds passed.")
    return 0


def _run_demo(args: argparse.Namespace) -> int:
    settings = _settings(args)
    service = WorkflowService(settings, checkpointer=memory_checkpointer())
    scenarios = [
        (
            "Auto-resolved facilities request",
            "maya@northstar.example",
            "My office chair is broken. Can I get a new one? No rush.",
            None,
        ),
        (
            "Reviewer approval: VPN reset",
            "leo@northstar.example",
            "My VPN keeps dropping and I can't connect. This is blocking my work.",
            Role.REVIEWER,
        ),
        (
            "Admin approval: stolen laptop",
            "ada@northstar.example",
            "My laptop was stolen at the airport. It has customer data on it.",
            Role.ADMIN,
        ),
    ]
    for label, email, text, approval_role in scenarios:
        print("=" * 78)
        print(label)
        print("=" * 78)
        outcome = service.submit(requester_email=email, text=text)
        _print_outcome(outcome)
        if outcome.interrupt and approval_role is not None:
            decision = ApprovalDecision(
                decision="approve",
                reviewer=f"demo-{approval_role.value}",
                role=approval_role,
                note="Approved in the CLI demo.",
            )
            outcome = service.resume(outcome.request_id, decision)
            _print_outcome(outcome)
    print("=" * 78)
    print(f"Audit chain: {service.verify_audit()}")
    service.close()
    return 0


def _read_text(args: argparse.Namespace) -> str:
    if args.text:
        return str(args.text)
    if args.file:
        return Path(args.file).read_text(encoding="utf-8")
    raise SystemExit("Provide --text or --file.")


def _run_submit(args: argparse.Namespace) -> int:
    settings = _settings(args)
    service = WorkflowService(settings)
    outcome = service.submit(
        requester_email=args.email,
        text=_read_text(args),
        role=Role(args.submit_role),
    )
    _print_outcome(outcome)
    if outcome.interrupt and (args.approve or args.reject or args.edit_action):
        if args.approve:
            decision = ApprovalDecision(
                decision="approve",
                reviewer=args.reviewer,
                role=Role(args.approve_role),
                note=args.note,
            )
        elif args.reject:
            decision = ApprovalDecision(
                decision="reject",
                reviewer=args.reviewer,
                role=Role(args.approve_role),
                note=args.note,
            )
        else:
            decision = ApprovalDecision(
                decision="edit",
                action=Action(args.edit_action),
                reviewer=args.reviewer,
                role=Role(args.approve_role),
                note=args.note,
            )
        outcome = service.resume(outcome.request_id, decision)
        _print_outcome(outcome)
    service.close()
    return 0


def _run_resume(args: argparse.Namespace) -> int:
    settings = _settings(args)
    service = WorkflowService(settings)
    if args.approve:
        decision = ApprovalDecision(
            decision="approve",
            reviewer=args.reviewer,
            role=Role(args.approve_role),
            note=args.note,
        )
    elif args.reject:
        decision = ApprovalDecision(
            decision="reject",
            reviewer=args.reviewer,
            role=Role(args.approve_role),
            note=args.note,
        )
    else:
        decision = ApprovalDecision(
            decision="edit",
            action=Action(args.edit_action),
            reviewer=args.reviewer,
            role=Role(args.approve_role),
            note=args.note,
        )
    outcome = service.resume(args.request_id, decision)
    _print_outcome(outcome)
    service.close()
    return 0


def _run_audit(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    audit = AuditLog(settings.audit_path)
    if args.verify:
        print(json.dumps(audit.verify(), indent=2))
    if args.request_id:
        events = audit.read(request_id=args.request_id)
        print(json.dumps(events, indent=2, ensure_ascii=False))
    elif not args.verify:
        for request in audit.list_requests(limit=args.limit):
            print(
                f"{request['request_id']}  {request['status']:<18} "
                f"{str(request.get('category')):<16} {str(request.get('route')):<28} "
                f"{str(request.get('summary') or '')[:60]}"
            )
    return 0


def _run_tools(args: argparse.Namespace) -> int:
    registry = build_registry(DemoTools())
    roles = ["employee", "reviewer", "admin", "system"]
    print(f"{'tool':<28}" + "".join(f"{role:<10}" for role in roles))
    for name, row in registry.matrix().items():
        print(f"{name:<28}" + "".join(f"{str(row[role]):<10}" for role in roles))
    return 0


def _run_samples(args: argparse.Namespace) -> int:
    from .service import DEMO_SAMPLES

    for index, sample in enumerate(DEMO_SAMPLES, start=1):
        print(f"{index}. {sample['label']}")
        print(f"   {sample['text']}")
        print(f"   Why: {sample['why']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="intake",
        description="Intake to Resolution: verified, human-in-the-loop agent workflow.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve = subparsers.add_parser("serve", help="Run the FastAPI app and demo UI.")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)
    serve.add_argument("--reload", action="store_true")
    serve.add_argument("--provider", choices=["mock", "openai"], default=None)
    serve.add_argument("--model", default=None)
    serve.set_defaults(func=_run_serve)

    generate = subparsers.add_parser("generate-dataset", help="Regenerate the synthetic eval set.")
    generate.add_argument("--count", type=int, default=120)
    generate.add_argument("--seed", type=int, default=7)
    generate.add_argument("--out", default=None)
    generate.set_defaults(func=_run_generate_dataset)

    evals = subparsers.add_parser("evals", help="Run the eval suite and write a report.")
    evals.add_argument("--limit", type=int, default=None)
    evals.add_argument("--out", default=None)
    evals.add_argument("--promote-failures", action="store_true")
    evals.add_argument("--strict", action="store_true")
    evals.add_argument("--provider", choices=["mock", "openai"], default=None)
    evals.add_argument("--model", default=None)
    evals.set_defaults(func=_run_evals)

    demo = subparsers.add_parser("demo", help="Run a scripted end-to-end demo.")
    demo.add_argument("--provider", choices=["mock", "openai"], default=None)
    demo.add_argument("--model", default=None)
    demo.set_defaults(func=_run_demo)

    submit = subparsers.add_parser("submit", help="Submit a request from the CLI.")
    submit.add_argument("--email", required=True)
    submit.add_argument("--text", default=None)
    submit.add_argument("--file", default=None)
    submit.add_argument(
        "--submit-role", default="employee", choices=["employee", "reviewer", "admin"]
    )
    submit.add_argument("--approve", action="store_true")
    submit.add_argument("--reject", action="store_true")
    submit.add_argument("--edit-action", default=None, choices=[action.value for action in Action])
    submit.add_argument("--approve-role", default="reviewer", choices=["reviewer", "admin"])
    submit.add_argument("--reviewer", default="cli-reviewer")
    submit.add_argument("--note", default=None)
    submit.add_argument("--provider", choices=["mock", "openai"], default=None)
    submit.add_argument("--model", default=None)
    submit.set_defaults(func=_run_submit)

    resume = subparsers.add_parser("resume", help="Resume a pending approval from the CLI.")
    resume.add_argument("--request-id", required=True)
    resume.add_argument("--approve", action="store_true")
    resume.add_argument("--reject", action="store_true")
    resume.add_argument("--edit-action", default=None, choices=[action.value for action in Action])
    resume.add_argument("--approve-role", default="reviewer", choices=["reviewer", "admin"])
    resume.add_argument("--reviewer", default="cli-reviewer")
    resume.add_argument("--note", default=None)
    resume.add_argument("--provider", choices=["mock", "openai"], default=None)
    resume.add_argument("--model", default=None)
    resume.set_defaults(func=_run_resume)

    audit = subparsers.add_parser("audit", help="Inspect or verify the audit log.")
    audit.add_argument("--request-id", default=None)
    audit.add_argument("--verify", action="store_true")
    audit.add_argument("--limit", type=int, default=20)
    audit.set_defaults(func=_run_audit)

    tools = subparsers.add_parser("tools", help="Print the role/tool permission matrix.")
    tools.set_defaults(func=_run_tools)

    samples = subparsers.add_parser("samples", help="Print the demo request samples.")
    samples.set_defaults(func=_run_samples)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
