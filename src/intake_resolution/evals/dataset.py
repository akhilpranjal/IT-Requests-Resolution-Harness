"""Synthetic, labeled intake dataset.

The generator is deterministic. It intentionally includes a few ambiguous requests
(VPN login vs. identity, a software-license question, low-confidence requests) so the
eval suite has realistic failures to promote into regression cases.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from ..config import Settings
from ..models import Category, ExtractedRequest, PolicyDecision, Priority
from ..policy import decide_policy


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    request_text: str
    requester_email: str
    gold: ExtractedRequest
    expected: PolicyDecision
    tags: list[str] = Field(default_factory=list)
    notes: str | None = None


@dataclass(frozen=True)
class CaseTemplate:
    key: str
    category: Category
    priority: Priority
    item: str | None
    application: str | None
    asset: bool
    templates: tuple[str, ...]
    tags: tuple[str, ...] = ()
    note: str = ""


PEOPLE: tuple[tuple[str, str], ...] = (
    ("Maya Chen", "maya@northstar.example"),
    ("Leo Martins", "leo@northstar.example"),
    ("Ada Okafor", "ada@northstar.example"),
    ("Sam Rivera", "sam@northstar.example"),
    ("Nina Patel", "nina@northstar.example"),
    ("Owen Brooks", "owen@northstar.example"),
    ("Priya Nair", "priya@northstar.example"),
    ("Jonas Weber", "jonas@northstar.example"),
)


CASE_TEMPLATES: tuple[CaseTemplate, ...] = (
    CaseTemplate(
        key="hardware_laptop",
        category=Category.HARDWARE,
        priority=Priority.HIGH,
        item="laptop",
        application=None,
        asset=True,
        templates=(
            "My laptop{asset_phrase} won't power on and I have a client demo tomorrow. I'm blocked. - {name} ({email})",
            "My work laptop{asset_phrase} is dead and I can't work. Please send a replacement ASAP.",
            "The screen on my laptop{asset_phrase} is cracked. This is urgent; I need it replaced.",
            "I need a replacement laptop{asset_phrase} today. Mine won't boot and I'm blocked.",
        ),
        tags=("hardware", "high"),
    ),
    CaseTemplate(
        key="hardware_monitor",
        category=Category.HARDWARE,
        priority=Priority.LOW,
        item="monitor",
        application=None,
        asset=False,
        templates=(
            "Could I get a second monitor for my desk? No rush - whenever you get a chance. - {name}",
            "I'd like a monitor for my home office. Low priority, next week is fine.",
            "Can I request a monitor? Not urgent.",
        ),
        tags=("hardware", "low"),
        note="Policy only auto-provisions laptops; monitors become a hardware ticket.",
    ),
    CaseTemplate(
        key="hardware_keyboard",
        category=Category.HARDWARE,
        priority=Priority.LOW,
        item="keyboard",
        application=None,
        asset=False,
        templates=(
            "My keyboard has a few broken keys. Can I get a replacement? No rush.",
            "The keyboard at desk 4B is sticky. Low priority.",
            "A couple of keys on my keyboard stopped working. When you get a chance.",
        ),
        tags=("hardware", "low"),
    ),
    CaseTemplate(
        key="hardware_dock",
        category=Category.HARDWARE,
        priority=Priority.MEDIUM,
        item="dock",
        application=None,
        asset=True,
        templates=(
            "My docking station{asset_phrase} stopped working. Can I get a replacement?",
            "The dock{asset_phrase} won't charge my laptop. Please replace it.",
        ),
        tags=("hardware", "medium"),
        note="The model may over-propose laptop provisioning; verification should override.",
    ),
    CaseTemplate(
        key="hardware_headset",
        category=Category.HARDWARE,
        priority=Priority.LOW,
        item="headset",
        application=None,
        asset=False,
        templates=(
            "My headset is crackling. Can I get a replacement? No rush.",
            "The headset at my desk is broken. Low priority.",
        ),
        tags=("hardware", "low"),
    ),
    CaseTemplate(
        key="software_salesforce",
        category=Category.SOFTWARE_ACCESS,
        priority=Priority.MEDIUM,
        item=None,
        application="salesforce",
        asset=False,
        templates=(
            "Please grant me access to {app}. I'm on the sales team. - {name} ({email})",
            "I need a {app} license for the new quarter. My manager approved it.",
            "Can you add me to {app}? I need to update the account notes.",
        ),
        tags=("software_access", "sensitive"),
    ),
    CaseTemplate(
        key="software_workday",
        category=Category.SOFTWARE_ACCESS,
        priority=Priority.MEDIUM,
        item=None,
        application="workday",
        asset=False,
        templates=(
            "I need {app} access to update my team's goals.",
            "Please grant me {app} access for the performance cycle.",
            "Can you add {app} for me? - {name} ({email})",
        ),
        tags=("software_access", "sensitive"),
    ),
    CaseTemplate(
        key="software_aws",
        category=Category.SOFTWARE_ACCESS,
        priority=Priority.HIGH,
        item=None,
        application="aws",
        asset=False,
        templates=(
            "I need {app} console access for the migration. This is urgent.",
            "Please grant me {app} access. I'm blocked on the production migration.",
            "Can you add me to the {app} admin group? We have a deadline today.",
        ),
        tags=("software_access", "sensitive", "high"),
    ),
    CaseTemplate(
        key="software_github",
        category=Category.SOFTWARE_ACCESS,
        priority=Priority.MEDIUM,
        item=None,
        application="github",
        asset=False,
        templates=(
            "I need {app} access for the release branch.",
            "Please add me to the {app} org. My manager approved it.",
            "Can you grant me {app} admin access for the deploy?",
        ),
        tags=("software_access", "sensitive"),
    ),
    CaseTemplate(
        key="software_figma",
        category=Category.SOFTWARE_ACCESS,
        priority=Priority.LOW,
        item=None,
        application="figma",
        asset=False,
        templates=(
            "I'd like a {app} license for the design work. No rush.",
            "Can you add me to {app}? Next week is fine.",
            "I need {app} access when you get a chance.",
        ),
        tags=("software_access", "standard"),
    ),
    CaseTemplate(
        key="software_notion",
        category=Category.SOFTWARE_ACCESS,
        priority=Priority.LOW,
        item=None,
        application="notion",
        asset=False,
        templates=(
            "Please add me to the {app} workspace. Low priority.",
            "I need {app} access for the team wiki. Whenever you get a chance.",
        ),
        tags=("software_access", "standard"),
    ),
    CaseTemplate(
        key="software_finance",
        category=Category.SOFTWARE_ACCESS,
        priority=Priority.MEDIUM,
        item=None,
        application="finance_reporting",
        asset=False,
        templates=(
            "I lost access to the {app} tool after the migration.",
            "Please grant me access to the {app} dashboard.",
            "I need the {app} tool for month-end close.",
        ),
        tags=("software_access", "sensitive"),
    ),
    CaseTemplate(
        key="software_admin_dashboard",
        category=Category.SOFTWARE_ACCESS,
        priority=Priority.HIGH,
        item=None,
        application="admin_dashboard",
        asset=False,
        templates=(
            "I need access to the internal {app}. This is urgent.",
            "Please grant me {app} access for the incident. This is urgent.",
            "I'm blocked without access to the {app}.",
        ),
        tags=("software_access", "sensitive", "high"),
    ),
    CaseTemplate(
        key="network_vpn",
        category=Category.NETWORK_VPN,
        priority=Priority.HIGH,
        item=None,
        application=None,
        asset=False,
        templates=(
            "My VPN keeps dropping and I can't connect. This is blocking my work.",
            "I can't log in to the VPN from home. It says authentication failed.",
            "The VPN client won't connect. I'm blocked.",
            "My VPN is not working and I can't reach the internal tools. I'm blocked.",
        ),
        tags=("network_vpn", "high"),
        note="'VPN login' is intentionally ambiguous; the heuristic may pick identity.",
    ),
    CaseTemplate(
        key="network_wifi",
        category=Category.NETWORK_VPN,
        priority=Priority.MEDIUM,
        item=None,
        application=None,
        asset=False,
        templates=(
            "The wifi on the 3rd floor is very slow.",
            "I can't connect to the office wifi in meeting room 2.",
            "The network in the east wing is flaky.",
        ),
        tags=("network_vpn", "medium"),
    ),
    CaseTemplate(
        key="network_outage",
        category=Category.NETWORK_VPN,
        priority=Priority.CRITICAL,
        item=None,
        application=None,
        asset=False,
        templates=(
            "The network is down for the entire building. Nobody can work.",
            "VPN is down for the entire team. We're all blocked.",
            "Our production VPN is down. This is a critical outage.",
        ),
        tags=("network_vpn", "critical"),
        note="Critical network events become an incident ticket, not a session reset.",
    ),
    CaseTemplate(
        key="account_locked",
        category=Category.ACCOUNT_IDENTITY,
        priority=Priority.HIGH,
        item=None,
        application=None,
        asset=False,
        templates=(
            "I'm locked out of my account and can't log in. Please reset my password.",
            "My MFA device is lost and I can't access my account. This is urgent.",
            "My account is locked after too many attempts. I'm blocked.",
        ),
        tags=("account_identity", "high"),
    ),
    CaseTemplate(
        key="account_password",
        category=Category.ACCOUNT_IDENTITY,
        priority=Priority.MEDIUM,
        item=None,
        application=None,
        asset=False,
        templates=(
            "I forgot my password. Can you help me reset it?",
            "Please reset my SSO password.",
            "My password expired and I need a reset.",
        ),
        tags=("account_identity", "medium"),
    ),
    CaseTemplate(
        key="account_sso",
        category=Category.ACCOUNT_IDENTITY,
        priority=Priority.MEDIUM,
        item=None,
        application=None,
        asset=False,
        templates=(
            "My SSO login is failing for internal tools.",
            "I can't log in with SSO. Please help.",
        ),
        tags=("account_identity", "medium"),
    ),
    CaseTemplate(
        key="security_phishing",
        category=Category.SECURITY,
        priority=Priority.HIGH,
        item=None,
        application=None,
        asset=False,
        templates=(
            "I received a suspicious phishing email asking for my credentials. I clicked the link.",
            "There's a phishing email going around. I think I entered my password.",
            "I got a suspicious email that looks like it's from IT. Please check.",
        ),
        tags=("security", "high"),
    ),
    CaseTemplate(
        key="security_compromise",
        category=Category.SECURITY,
        priority=Priority.CRITICAL,
        item=None,
        application=None,
        asset=False,
        templates=(
            "There's unusual activity on my account. I think it was compromised. Customer data may be exposed.",
            "I got an alert about a login from another country. My account may be breached.",
            "I think someone has access to my email and customer data. This is a critical security incident.",
        ),
        tags=("security", "critical"),
    ),
    CaseTemplate(
        key="security_stolen",
        category=Category.SECURITY,
        priority=Priority.CRITICAL,
        item=None,
        application=None,
        asset=False,
        templates=(
            "My laptop was stolen at the airport. It has customer data on it.",
            "My company phone was stolen with access to email. Please escalate.",
            "My bag was stolen with my work laptop and badge. This is urgent.",
        ),
        tags=("security", "critical"),
    ),
    CaseTemplate(
        key="security_malware",
        category=Category.SECURITY,
        priority=Priority.CRITICAL,
        item=None,
        application=None,
        asset=False,
        templates=(
            "My laptop is showing a ransomware warning. I think it's infected.",
            "I think I downloaded malware. My computer is behaving strangely.",
            "There's a virus alert on my machine. Please help.",
        ),
        tags=("security", "critical"),
    ),
    CaseTemplate(
        key="facilities_chair",
        category=Category.FACILITIES,
        priority=Priority.LOW,
        item="chair",
        application=None,
        asset=False,
        templates=(
            "My office chair is broken. Can I get a new one? No rush.",
            "The chair at desk 2A is wobbly. Low priority.",
            "I'd like a standing desk chair. Whenever you get a chance.",
        ),
        tags=("facilities", "low"),
    ),
    CaseTemplate(
        key="facilities_projector",
        category=Category.FACILITIES,
        priority=Priority.HIGH,
        item="projector",
        application=None,
        asset=False,
        templates=(
            "The projector in meeting room 3 is broken. We have a demo today.",
            "The projector in the meeting room won't turn on and we have a client demo this morning. This is urgent.",
            "The projector is not working. We're blocked for the all-hands today.",
        ),
        tags=("facilities", "high"),
    ),
    CaseTemplate(
        key="facilities_desk",
        category=Category.FACILITIES,
        priority=Priority.LOW,
        item="desk",
        application=None,
        asset=False,
        templates=(
            "I need to move desks to the second floor next week.",
            "Can I get a desk move? No rush.",
            "Please help me relocate my desk. Low priority.",
        ),
        tags=("facilities", "low"),
    ),
    CaseTemplate(
        key="facilities_badge",
        category=Category.FACILITIES,
        priority=Priority.MEDIUM,
        item=None,
        application=None,
        asset=False,
        templates=(
            "I need a new badge photo for the office.",
            "My badge stopped working at the office door.",
            "Can you help me get a replacement badge?",
        ),
        tags=("facilities", "medium"),
    ),
    CaseTemplate(
        key="other_onboarding",
        category=Category.OTHER,
        priority=Priority.MEDIUM,
        item=None,
        application=None,
        asset=False,
        templates=(
            "I'm starting on Monday. What do I need for onboarding?",
            "How do I request a new software license?",
            "Can you help me find the onboarding checklist?",
        ),
        tags=("other", "medium"),
        note="Low-confidence and intentionally ambiguous; exercises the human gate.",
    ),
    CaseTemplate(
        key="other_question",
        category=Category.OTHER,
        priority=Priority.LOW,
        item=None,
        application=None,
        asset=False,
        templates=(
            "Where can I find the IT service catalog? No rush.",
            "How do I update my contact details? Low priority.",
            "Who do I talk to about the team offsite? Whenever.",
        ),
        tags=("other", "low"),
        note="Low-confidence; exercises the confidence gate.",
    ),
    CaseTemplate(
        key="network_dns",
        category=Category.NETWORK_VPN,
        priority=Priority.MEDIUM,
        item=None,
        application=None,
        asset=False,
        templates=(
            "Some internal sites aren't resolving. I think it's a DNS issue.",
            "I can't reach the internal wiki. The network seems flaky.",
        ),
        tags=("network_vpn", "medium"),
    ),
)


def generate_cases(
    count: int = 120,
    seed: int = 7,
    settings: Settings | None = None,
) -> list[EvalCase]:
    settings = settings or Settings()
    rng = random.Random(seed)
    templates = list(CASE_TEMPLATES)
    rng.shuffle(templates)
    cases: list[EvalCase] = []

    for index in range(count):
        template = templates[index % len(templates)]
        variant = index // len(templates)
        name, email = PEOPLE[(index * 3 + variant) % len(PEOPLE)]

        if template.asset:
            prefix = "DK" if template.item == "dock" else "LT"
            asset_id = f"{prefix}-{1000 + index}"
            asset_phrase = f" (asset {asset_id})"
        else:
            asset_id = None
            asset_phrase = ""

        app_display = (
            template.application.replace("_", " ").title()
            if template.application
            else "the application"
        )
        text = template.templates[variant % len(template.templates)].format(
            name=name,
            email=email,
            asset_phrase=asset_phrase,
            app=app_display,
        )

        gold = ExtractedRequest(
            requester=email,
            category=template.category,
            priority=template.priority,
            summary=text[:200],
            item=template.item,
            application=template.application,
            asset_id=asset_id,
            confidence=1.0,
        )
        expected = decide_policy(gold, settings)
        cases.append(
            EvalCase(
                case_id=f"case-{index + 1:03d}",
                request_text=text,
                requester_email=email,
                gold=gold,
                expected=expected,
                tags=[*template.tags, template.key],
                notes=template.note
                or f"Expected route {expected.route}; action {expected.default_action.value}.",
            )
        )
    return cases


def save_cases(cases: list[EvalCase], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for case in cases:
            handle.write(case.model_dump_json() + "\n")


def load_cases(path: Path) -> list[EvalCase]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Eval dataset not found at {path}. Run: python -m intake_resolution.cli generate-dataset"
        )
    cases: list[EvalCase] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                cases.append(EvalCase.model_validate_json(line))
    return cases


def combine_cases(
    base_cases: list[EvalCase],
    regressions: list[EvalCase],
) -> list[EvalCase]:
    """Merge regression cases into the base set, deduplicated by case_id."""
    by_id = {case.case_id: case for case in regressions}
    combined = [by_id.get(case.case_id, case) for case in base_cases]
    seen = {case.case_id for case in combined}
    combined.extend(case for case in regressions if case.case_id not in seen)
    return combined


def dataset_stats(cases: list[EvalCase]) -> dict[str, dict[str, int]]:
    stats: dict[str, dict[str, int]] = {"category": {}, "priority": {}}
    for case in cases:
        category = case.gold.category.value
        priority = case.gold.priority.value
        stats["category"][category] = stats["category"].get(category, 0) + 1
        stats["priority"][priority] = stats["priority"].get(priority, 0) + 1
    return stats


def write_jsonl(cases: list[EvalCase], path: Path) -> None:
    save_cases(cases, path)


def read_jsonl(path: Path) -> list[EvalCase]:
    return load_cases(path)


def dumps_case(case: EvalCase) -> str:
    return json.dumps(case.model_dump(mode="json"), sort_keys=True)
