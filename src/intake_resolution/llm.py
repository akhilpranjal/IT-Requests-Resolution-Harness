"""LLM providers.

Two providers ship with the project:

* ``MockProvider`` is deterministic, needs no API key, and is used by tests, CI and
  the committed eval baseline. It behaves like a small, imperfect extraction model.
* ``OpenAICompatibleProvider`` talks to any OpenAI-compatible ``/chat/completions``
  endpoint (OpenAI, Azure OpenAI, Groq, Ollama, vLLM, ...).

The rest of the system only depends on the ``LLMProvider`` protocol, so swapping the
model does not change the workflow, policy, permissions or eval harness.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from .config import Settings
from .models import (
    Action,
    Category,
    ExtractedRequest,
    ModelProposal,
    PolicyDecision,
    Priority,
)

EXTRACTION_SYSTEM_PROMPT = """You are an IT service-desk intake extraction model.
Return ONLY a JSON object with exactly these keys:
  requester (string), category (string), priority (string), summary (string),
  item (string or null), application (string or null), asset_id (string or null),
  confidence (number between 0 and 1).

Allowed categories: hardware, software_access, network_vpn, account_identity,
security, facilities, other.
Allowed priorities: low, medium, high, critical.

Rules:
- Use the authenticated requester email exactly as provided.
- item is the concrete hardware or facility item, for example laptop, monitor, chair.
- application is the named application, for example salesforce, figma, aws.
- asset_id is an asset tag, for example LT-1042.
- confidence is your confidence in the extracted fields.
- Do NOT decide routing, approval, risk, or which tool to use. Code does that.
"""

PROPOSAL_SYSTEM_PROMPT = """You are an IT service-desk action proposal model.
You receive an extracted request and a policy decision. Propose exactly one action.
Return ONLY a JSON object with exactly these keys:
  action (string), rationale (string), confidence (number between 0 and 1).

You may only choose an action from allowed_actions. Code will verify your proposal and
may override it. Do not invent tools, permissions, or routes.
"""

ACTION_CATALOG = """Actions:
- reset_vpn: reset a user's VPN session.
- reset_password: send a password reset to the requester.
- provision_laptop: reserve and ship a replacement laptop.
- grant_access: grant access to a named application.
- escalate_security: open a security incident.
- create_ticket: create a service-desk ticket.
- route_to_team: route the request to a team queue.
"""


class LLMError(RuntimeError):
    """Raised when a provider cannot return a usable completion."""


@dataclass
class LLMResult:
    text: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_ms: float
    cost_is_estimate: bool = False


class LLMProvider(Protocol):
    name: str
    model: str

    def extract(self, *, request_text: str, requester_email: str) -> LLMResult: ...

    def propose(
        self,
        *,
        extraction: ExtractedRequest,
        policy: PolicyDecision,
        request_text: str,
    ) -> LLMResult: ...


def estimate_tokens(text: str) -> int:
    """Cheap token estimate used for the mock provider and fallback accounting."""
    return max(1, len(text) // 4)


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from a model response, tolerating markdown fences."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise LLMError("Model did not return a JSON object")
    try:
        value = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise LLMError(f"Model returned invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise LLMError("Model JSON must be an object")
    return value


def _first_sentence(text: str, limit: int = 200) -> str:
    normalized = re.sub(r"\s+", " ", text.strip())
    parts = re.split(r"(?<=[.!?])\s+", normalized, maxsplit=1)
    sentence = parts[0] if parts else normalized
    if len(sentence) > limit:
        sentence = sentence[: limit - 3].rstrip() + "..."
    return sentence or normalized[:limit]


class MockProvider:
    """A deterministic, deliberately imperfect extraction baseline.

    It uses simple keyword heuristics. The imperfections are useful: the eval suite
    exercises real failure paths (wrong category, wrong priority, policy overrides)
    without needing an external model or network access.
    """

    name = "mock"
    model = "heuristic-v1"

    SECURITY_TERMS = (
        "phishing",
        "malware",
        "ransomware",
        "virus",
        "infected",
        "breach",
        "compromised",
        "unusual activity",
        "stolen",
        "lost my company phone",
        "customer data",
        "security incident",
        "suspicious email",
        "login from another country",
        "credentials",
    )
    ACCOUNT_TERMS = (
        "password",
        "locked out",
        "mfa",
        "sso",
        "can't log in",
        "cannot log in",
        "login is failing",
        "account is locked",
    )
    NETWORK_TERMS = (
        "vpn",
        "wifi",
        "wi-fi",
        "network",
        "dns",
        "connectivity",
        "can't connect",
        "cannot connect",
        "internal sites",
        "internal wiki",
        "flaky",
    )
    HARDWARE_TERMS = (
        "laptop",
        "monitor",
        "keyboard",
        "mouse",
        "dock",
        "docking station",
        "headset",
        "webcam",
        "desk phone",
    )
    SOFTWARE_TERMS = (
        "access",
        "license",
        "software",
        "application",
        "tool",
        "workspace",
        "dashboard",
        "salesforce",
        "workday",
        "aws",
        "github",
        "figma",
        "notion",
        "okta",
        "finance reporting",
        "admin dashboard",
    )
    FACILITIES_TERMS = (
        "chair",
        "desk",
        "badge",
        "meeting room",
        "projector",
        "office",
        "move desks",
        "facilities",
        "door",
    )

    CRITICAL_TERMS = (
        "critical",
        "entire team",
        "whole team",
        "entire building",
        "everyone",
        "all users",
        "outage",
        "ransomware",
        "stolen",
        "breach",
        "breached",
        "compromised",
        "customer data",
        "malware",
        "virus",
        "infected",
        "security incident",
    )
    HIGH_TERMS = (
        "urgent",
        "asap",
        "blocked",
        "blocking",
        "can't work",
        "cannot work",
        "deadline",
        "today",
        "locked out",
        "lost my",
        "mfa device is lost",
        "suspicious",
        "phishing",
        "unusual activity",
        "login from another country",
        "authentication failed",
        "demo tomorrow",
        "this morning",
    )
    LOW_TERMS = (
        "no rush",
        "when you get a chance",
        "low priority",
        "next week",
        "whenever",
        "not urgent",
    )

    ITEM_ALIASES = (
        ("docking station", "dock"),
        ("dock", "dock"),
        ("laptop", "laptop"),
        ("monitor", "monitor"),
        ("keyboard", "keyboard"),
        ("mouse", "mouse"),
        ("headset", "headset"),
        ("webcam", "webcam"),
        ("chair", "chair"),
        ("projector", "projector"),
        ("desk phone", "desk phone"),
        ("desk", "desk"),
    )
    APP_ALIASES = (
        ("salesforce", "salesforce"),
        ("workday", "workday"),
        ("aws", "aws"),
        ("github", "github"),
        ("figma", "figma"),
        ("notion", "notion"),
        ("okta", "okta"),
        ("finance reporting", "finance_reporting"),
        ("admin dashboard", "admin_dashboard"),
    )
    ASSET_RE = re.compile(r"\b([A-Z]{2,4}-\d{3,6})\b", re.IGNORECASE)

    def __init__(self, settings: Settings):
        self.settings = settings

    def _cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens * self.settings.pricing_input_per_mtok / 1_000_000
            + completion_tokens * self.settings.pricing_output_per_mtok / 1_000_000
        )

    def _result(self, text: str, prompt: str, started: float) -> LLMResult:
        prompt_tokens = estimate_tokens(prompt) + 120
        completion_tokens = estimate_tokens(text)
        return LLMResult(
            text=text,
            provider=self.name,
            model=self.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=self._cost(prompt_tokens, completion_tokens),
            latency_ms=(time.perf_counter() - started) * 1000,
            cost_is_estimate=True,
        )

    @staticmethod
    def _has_term(text: str, term: str) -> bool:
        """Match a keyword, ignoring a simple preceding negation ("not urgent")."""
        if " " in term:
            return term in text
        pattern = re.compile(rf"\b{re.escape(term)}\b")
        for match in pattern.finditer(text):
            prefix = text[max(0, match.start() - 5) : match.start()].strip()
            if prefix.endswith("not") or prefix.endswith("no"):
                continue
            return True
        return False

    def _category(self, text: str) -> Category:
        if any(self._has_term(text, term) for term in self.SECURITY_TERMS):
            return Category.SECURITY
        if any(self._has_term(text, term) for term in self.ACCOUNT_TERMS):
            return Category.ACCOUNT_IDENTITY
        if any(self._has_term(text, term) for term in self.NETWORK_TERMS):
            return Category.NETWORK_VPN
        # An explicit request for a named application is software access even if the
        # requester also mentions their laptop or another device.
        if self._application(text, Category.SOFTWARE_ACCESS) and any(
            term in text for term in ("access", "license", "workspace", "add me")
        ):
            return Category.SOFTWARE_ACCESS
        if any(self._has_term(text, term) for term in self.HARDWARE_TERMS):
            return Category.HARDWARE
        if any(self._has_term(text, term) for term in self.SOFTWARE_TERMS):
            return Category.SOFTWARE_ACCESS
        if any(self._has_term(text, term) for term in self.FACILITIES_TERMS):
            return Category.FACILITIES
        return Category.OTHER

    def _priority(self, text: str) -> Priority:
        if any(self._has_term(text, term) for term in self.CRITICAL_TERMS):
            return Priority.CRITICAL
        if any(self._has_term(text, term) for term in self.HIGH_TERMS):
            return Priority.HIGH
        if any(self._has_term(text, term) for term in self.LOW_TERMS):
            return Priority.LOW
        return Priority.MEDIUM

    def _item(self, text: str) -> str | None:
        for alias, canonical in self.ITEM_ALIASES:
            if alias in text:
                return canonical
        return None

    def _application(self, text: str, category: Category) -> str | None:
        if category is not Category.SOFTWARE_ACCESS:
            return None
        for alias, canonical in self.APP_ALIASES:
            if alias == "aws":
                if re.search(r"\baws\b", text):
                    return canonical
            elif alias in text:
                return canonical
        return None

    def _asset_id(self, text: str) -> str | None:
        match = self.ASSET_RE.search(text)
        return match.group(1).upper() if match else None

    def _confidence(
        self, text: str, category: Category, item: str | None, app: str | None
    ) -> float:
        confidence = 0.92
        if category is Category.OTHER:
            confidence -= 0.24
        if category is Category.SOFTWARE_ACCESS and not app:
            confidence -= 0.10
        if category is Category.HARDWARE and not item:
            confidence -= 0.08
        if len(text) < 40:
            confidence -= 0.08
        if "not sure" in text or "maybe" in text:
            confidence -= 0.10
        return round(max(0.35, min(0.99, confidence)), 2)

    def extract(self, *, request_text: str, requester_email: str) -> LLMResult:
        started = time.perf_counter()
        text = re.sub(r"\s+", " ", request_text.lower())
        category = self._category(text)
        # item is only actionable for hardware/facilities provisioning. Do not pull
        # an incidental "laptop" mention out of a security report.
        item = self._item(text) if category in {Category.HARDWARE, Category.FACILITIES} else None
        application = self._application(text, category)
        extraction = ExtractedRequest(
            requester=requester_email,
            category=category,
            priority=self._priority(text),
            summary=_first_sentence(request_text),
            item=item,
            application=application,
            asset_id=self._asset_id(request_text),
            confidence=self._confidence(text, category, item, application),
        )
        payload = extraction.model_dump_json()
        prompt = f"requester: {requester_email}\nrequest: {request_text}"
        return self._result(payload, prompt, started)

    def _obvious_action(self, extraction: ExtractedRequest) -> Action:
        if extraction.category is Category.SECURITY:
            return Action.ESCALATE_SECURITY
        if extraction.category is Category.NETWORK_VPN:
            return Action.RESET_VPN
        if extraction.category is Category.HARDWARE:
            if extraction.item in {"laptop", "monitor", "dock"}:
                return Action.PROVISION_LAPTOP
            return Action.CREATE_TICKET
        if extraction.category is Category.SOFTWARE_ACCESS:
            return Action.GRANT_ACCESS if extraction.application else Action.CREATE_TICKET
        if extraction.category is Category.ACCOUNT_IDENTITY:
            summary = extraction.summary.lower()
            return (
                Action.RESET_PASSWORD
                if "password" in summary or "locked" in summary
                else Action.CREATE_TICKET
            )
        if extraction.category is Category.FACILITIES:
            return Action.ROUTE_TO_TEAM
        return Action.CREATE_TICKET

    def propose(
        self,
        *,
        extraction: ExtractedRequest,
        policy: PolicyDecision,
        request_text: str,
    ) -> LLMResult:
        started = time.perf_counter()
        obvious = self._obvious_action(extraction)
        # Deliberately propose the semantically obvious action even when policy forbids
        # it. The verification node catches and overrides this.
        action = policy.default_action if obvious in policy.allowed_actions else obvious
        proposal = ModelProposal(
            action=action,
            rationale=(
                f"Request looks like {extraction.category.value}; "
                f"the best matching action is {action.value}."
            ),
            confidence=extraction.confidence,
        )
        payload = proposal.model_dump_json()
        prompt = (
            f"{EXTRACTION_SYSTEM_PROMPT}\n{PROPOSAL_SYSTEM_PROMPT}\n"
            f"{extraction.model_dump_json()}\n{policy.model_dump_json()}\n{request_text}"
        )
        return self._result(payload, prompt, started)


class OpenAICompatibleProvider:
    """Minimal client for any OpenAI-compatible chat-completions endpoint."""

    name = "openai"

    def __init__(self, settings: Settings, client: httpx.Client | None = None):
        self.settings = settings
        self.model = settings.llm_model
        self._client = client
        self._owns_client = client is None

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client()
        return self._client

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()

    def _chat(self, system: str, user: str) -> LLMResult:
        started = time.perf_counter()
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.settings.llm_temperature,
        }
        if self.settings.llm_json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        if self.settings.llm_api_key:
            headers["Authorization"] = f"Bearer {self.settings.llm_api_key}"
        try:
            response = self.client.post(
                f"{self.settings.llm_base_url}/chat/completions",
                json=payload,
                headers=headers,
                timeout=self.settings.llm_timeout_s,
            )
            response.raise_for_status()
            data = response.json()
            text = data["choices"][0]["message"]["content"]
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc

        usage = data.get("usage", {}) if isinstance(data, dict) else {}
        prompt_tokens = int(usage.get("prompt_tokens") or estimate_tokens(system + user))
        completion_tokens = int(usage.get("completion_tokens") or estimate_tokens(text))
        cost = (
            prompt_tokens * self.settings.pricing_input_per_mtok / 1_000_000
            + completion_tokens * self.settings.pricing_output_per_mtok / 1_000_000
        )
        return LLMResult(
            text=text,
            provider=self.name,
            model=self.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost,
            latency_ms=(time.perf_counter() - started) * 1000,
            cost_is_estimate=False,
        )

    def extract(self, *, request_text: str, requester_email: str) -> LLMResult:
        user = f"Authenticated requester: {requester_email}\n\nRequest:\n{request_text}"
        return self._chat(EXTRACTION_SYSTEM_PROMPT, user)

    def propose(
        self,
        *,
        extraction: ExtractedRequest,
        policy: PolicyDecision,
        request_text: str,
    ) -> LLMResult:
        user = (
            f"{ACTION_CATALOG}\n"
            f"Extracted request:\n{extraction.model_dump_json(indent=2)}\n\n"
            f"Policy decision:\n{policy.model_dump_json(indent=2)}\n\n"
            f"Original request:\n{request_text}"
        )
        return self._chat(PROPOSAL_SYSTEM_PROMPT, user)


def build_provider(settings: Settings) -> LLMProvider:
    provider = settings.llm_provider.strip().lower()
    if provider == "mock":
        return MockProvider(settings)
    if provider in {
        "openai",
        "openai_compatible",
        "openai-compatible",
        "gemini",
        "google",
    }:
        return OpenAICompatibleProvider(settings)
    raise ValueError(
        f"Unknown LLM_PROVIDER={settings.llm_provider!r}. Use 'mock', 'openai' or 'gemini'."
    )
