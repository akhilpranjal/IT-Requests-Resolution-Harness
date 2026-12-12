"""Shared review-queue storage and human-labeled eval case tests."""

from __future__ import annotations

import pytest

from intake_resolution.evals.dataset import load_cases
from intake_resolution.models import Category, ExtractedRequest, Priority
from intake_resolution.review import ReviewError, ReviewStore, load_evaluation_cases
from intake_resolution.service import WorkflowOutcome


def observation(request_id: str = "req_real_1") -> WorkflowOutcome:
    return WorkflowOutcome(
        request_id=request_id,
        status="resolved",
        state={
            "request_id": request_id,
            "requester_email": "maya@example.com",
            "request_text": "My office chair is broken. Please replace it soon.",
            "extraction": {
                "requester": "maya@example.com",
                "category": "other",
                "priority": "medium",
                "summary": "My office chair is broken.",
                "confidence": 0.0,
            },
            "error": "Provider returned 404.",
        },
    )


def test_real_request_is_shared_and_reviewed_case_is_saved(settings) -> None:
    first_session = ReviewStore(settings.review_db_path, settings)
    second_session = ReviewStore(settings.review_db_path, settings)
    first_session.record_request(
        observation(),
        requester_email="maya@example.com",
        request_text="My office chair is broken. Please replace it soon.",
        provider="gemini",
        model="gemini-example",
    )

    pending = second_session.pending_requests()

    assert len(pending) == 1
    assert pending[0]["request_id"] == "req_real_1"
    assert pending[0]["state"]["error"] == "Provider returned 404."

    gold = ExtractedRequest(
        requester="maya@example.com",
        category=Category.FACILITIES,
        priority=Priority.HIGH,
        summary="My office chair is broken.",
        item="chair",
        confidence=1.0,
    )
    saved = second_session.review_request(
        "req_real_1",
        reviewer_email="reviewer@example.com",
        gold=gold,
    )

    assert saved is not None
    assert saved.case_id == "real-req_real_1"
    assert saved.gold.category is Category.FACILITIES
    assert saved.expected.route == "Facilities"
    assert first_session.pending_requests() == []
    assert first_session.eval_cases() == [saved]
    reviewed = first_session.reviewed_requests()
    assert reviewed[0]["request_id"] == "req_real_1"
    assert reviewed[0]["predicted"]["category"] == "other"
    assert reviewed[0]["case"].gold.category is Category.FACILITIES

    with pytest.raises(ReviewError, match="already been reviewed"):
        second_session.review_request(
            "req_real_1",
            reviewer_email="reviewer@example.com",
            gold=gold,
        )


def test_review_without_adding_case_removes_it_from_pending(settings) -> None:
    store = ReviewStore(settings.review_db_path, settings)
    store.record_request(
        observation(),
        requester_email="maya@example.com",
        request_text="My office chair is broken. Please replace it soon.",
        provider="mock",
        model="heuristic-v1",
    )

    assert (
        store.review_request(
            "req_real_1",
            reviewer_email="reviewer@example.com",
            gold=None,
        )
        is None
    )
    assert store.pending_requests() == []
    assert store.eval_cases() == []


def test_reviewed_real_case_is_included_in_future_eval_loads(settings) -> None:
    store = ReviewStore(settings.review_db_path, settings)
    store.record_request(
        observation(),
        requester_email="maya@example.com",
        request_text="My office chair is broken. Please replace it soon.",
        provider="mock",
        model="heuristic-v1",
    )
    store.review_request(
        "req_real_1",
        reviewer_email="reviewer@example.com",
        gold=ExtractedRequest(
            requester="maya@example.com",
            category=Category.FACILITIES,
            priority=Priority.HIGH,
            summary="My office chair is broken.",
            item="chair",
            confidence=1.0,
        ),
    )

    cases = load_evaluation_cases(settings)

    assert len(cases) == len(load_cases(settings.eval_cases_path)) + 1
    assert cases[-1].case_id == "real-req_real_1"
