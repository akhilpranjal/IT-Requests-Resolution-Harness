"""Provider parsing and the deterministic mock heuristic."""

from __future__ import annotations

import pytest

from intake_resolution.config import Settings
from intake_resolution.llm import (
    LLMError,
    MockProvider,
    OpenAICompatibleProvider,
    build_provider,
    parse_json_object,
)


def test_parse_json_object_accepts_fenced_json() -> None:
    assert parse_json_object('```json\n{"action": "reset_vpn"}\n```') == {"action": "reset_vpn"}


def test_parse_json_object_accepts_surrounding_prose() -> None:
    assert parse_json_object('Here you go: {"a": 1} thanks') == {"a": 1}


def test_parse_json_object_rejects_non_json() -> None:
    with pytest.raises(LLMError):
        parse_json_object("I cannot help with that")


def test_build_provider_rejects_unknown_names(settings: Settings) -> None:
    with pytest.raises(ValueError):
        build_provider(Settings(llm_provider="mystery"))


@pytest.mark.parametrize("name", ["gemini", "google"])
def test_build_provider_accepts_gemini_names(name: str) -> None:
    provider = build_provider(Settings(llm_provider=name))

    assert isinstance(provider, OpenAICompatibleProvider)


@pytest.mark.parametrize(
    ("text", "category"),
    [
        ("My laptop screen is cracked", "hardware"),
        ("I need access to Figma", "software_access"),
        ("Please provision my Okta account", "software_access"),
        ("My VPN keeps dropping", "network_vpn"),
        ("I am locked out of my account", "account_identity"),
        ("I received a phishing email", "security"),
        ("My office chair is broken", "facilities"),
        ("Where can I find the style guide?", "other"),
    ],
)
def test_mock_provider_classifies_each_category(
    settings: Settings, text: str, category: str
) -> None:
    result = MockProvider(settings).extract(request_text=text, requester_email="maya@example.com")
    parsed = parse_json_object(result.text)

    assert parsed["category"] == category
    assert parsed["requester"] == "maya@example.com"
    assert result.cost_is_estimate is True


def test_mock_provider_ignores_negated_urgency(settings: Settings) -> None:
    provider = MockProvider(settings)

    urgent = parse_json_object(
        provider.extract(
            request_text="This is urgent and blocking my work.",
            requester_email="maya@example.com",
        ).text
    )
    calm = parse_json_object(
        provider.extract(
            request_text="Not urgent, no rush at all.",
            requester_email="maya@example.com",
        ).text
    )

    assert urgent["priority"] == "high"
    assert calm["priority"] == "low"


def test_mock_provider_extracts_application_and_asset(settings: Settings) -> None:
    parsed = parse_json_object(
        MockProvider(settings)
        .extract(
            request_text="Please give me access to Salesforce on my laptop LT-1042.",
            requester_email="maya@example.com",
        )
        .text
    )

    assert parsed["category"] == "software_access"
    assert parsed["application"] == "salesforce"
    assert parsed["asset_id"] == "LT-1042"


def test_mock_provider_extracts_okta_and_desk_phone(settings: Settings) -> None:
    provider = MockProvider(settings)

    okta = parse_json_object(
        provider.extract(
            request_text="I need access to Okta.",
            requester_email="maya@example.com",
        ).text
    )
    phone = parse_json_object(
        provider.extract(
            request_text="My desk phone is broken.",
            requester_email="maya@example.com",
        ).text
    )

    assert okta["application"] == "okta"
    assert phone["item"] == "desk phone"
    assert phone["category"] == "hardware"
