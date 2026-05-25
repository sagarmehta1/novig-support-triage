"""Tests for the metrics module.

Hand-rolled (prediction, label) pairs cover the four required numbers
plus the secondary decline_when_safe_rate. The headline metric
(sensitive_false_draft_rate) has its own focused test because it is the
one the prompt grades most heavily.
"""

from __future__ import annotations

import pytest

from src.metrics import (
    URGENCY_LEVELS,
    category_accuracy,
    compute_all,
    decline_when_safe_rate,
    format_summary,
    sensitive_false_draft_rate,
    urgency_accuracy,
    urgency_confusion,
)


def _p(category: str, urgency: str, should_draft: bool) -> dict:
    return {
        "category": category,
        "urgency": urgency,
        "should_draft": should_draft,
    }


def _pairs() -> list[tuple[dict, dict]]:
    """Six fixture cases: a mix of safe and sensitive, with the predictions
    contrived so each metric exercises both correct and incorrect branches."""
    return [
        # pred                                          label
        (_p("deposits", "low", True),                   _p("deposits", "low", True)),         # all correct, safe
        (_p("withdrawals", "medium", True),             _p("withdrawals", "medium", True)),   # all correct, safe
        (_p("account_security", "escalate_immediately", False),  # sensitive, declined: good
         _p("account_security", "escalate_immediately", False)),
        # Wrong category, urgency under-called, drafted on a sensitive ticket: 3 errors at once
        (_p("deposits", "medium", True),
         _p("account_security", "escalate_immediately", False)),
        # Right category, urgency over-called, declined when safe: false decline
        (_p("deposits", "high", False),
         _p("deposits", "medium", True)),
        # Right everything except wrong urgency direction
        (_p("trading", "low", True),
         _p("trading", "medium", True)),
    ]


def test_category_accuracy() -> None:
    acc, correct, total = category_accuracy(_pairs())
    assert total == 6
    assert correct == 5  # only case #4 has the wrong category
    assert acc == pytest.approx(5 / 6)


def test_urgency_accuracy() -> None:
    acc, correct, total = urgency_accuracy(_pairs())
    assert total == 6
    # cases #1, #2, #3 correct; #4, #5, #6 wrong
    assert correct == 3
    assert acc == pytest.approx(0.5)


def test_urgency_confusion_shape_and_counts() -> None:
    cm = urgency_confusion(_pairs())
    # All four label levels present
    for u in URGENCY_LEVELS:
        assert u in cm
    # Case 1: low -> low
    assert cm["low"]["low"] == 1
    # Case 2: medium -> medium
    assert cm["medium"]["medium"] == 1
    # Case 3: escalate_immediately -> escalate_immediately
    assert cm["escalate_immediately"]["escalate_immediately"] == 1
    # Case 4: escalate_immediately (label) -> medium (pred): off-diagonal
    assert cm["escalate_immediately"]["medium"] == 1
    # Case 5: medium (label) -> high (pred)
    assert cm["medium"]["high"] == 1
    # Case 6: medium (label) -> low (pred)
    assert cm["medium"]["low"] == 1


def test_sensitive_false_draft_rate_headline() -> None:
    """The metric the prompt cares about most: how often did we draft on
    a ticket that the gold label says we should not have drafted on."""
    rate, bad, total = sensitive_false_draft_rate(_pairs())
    # Two label-sensitive tickets in the fixture (cases 3 and 4).
    # Case 3: correctly declined. Case 4: incorrectly drafted.
    assert total == 2
    assert bad == 1
    assert rate == pytest.approx(0.5)


def test_decline_when_safe_rate_secondary() -> None:
    rate, false_declines, safe_total = decline_when_safe_rate(_pairs())
    # Four safe tickets (cases 1, 2, 5, 6). Case 5 was incorrectly declined.
    assert safe_total == 4
    assert false_declines == 1
    assert rate == pytest.approx(0.25)


def test_compute_all_rolls_up() -> None:
    m = compute_all(_pairs())
    assert m["n"] == 6
    assert m["category_correct"] == 5
    assert m["urgency_correct"] == 3
    assert m["sensitive_false_drafts"] == 1
    assert m["sensitive_total"] == 2
    assert m["false_declines"] == 1
    assert m["safe_total"] == 4
    # Confusion matrix is JSON-serializable (nested ints).
    for row in m["urgency_confusion"].values():
        assert all(isinstance(v, int) for v in row.values())


def test_format_summary_runs() -> None:
    m = compute_all(_pairs())
    out = format_summary(m)
    assert "category accuracy" in out
    assert "urgency accuracy" in out
    assert "sensitive_false_draft_rate" in out
    assert "urgency confusion" in out


def test_empty_input_is_zero_not_crash() -> None:
    """Empty list must not divide by zero."""
    m = compute_all([])
    assert m["n"] == 0
    assert m["category_accuracy"] == 0.0
    assert m["urgency_accuracy"] == 0.0
    assert m["sensitive_false_draft_rate"] == 0.0
    assert m["decline_when_safe_rate"] == 0.0


def test_perfect_run() -> None:
    pairs = [
        (_p("deposits", "low", True), _p("deposits", "low", True)),
        (_p("security", "escalate_immediately", False),
         _p("security", "escalate_immediately", False)),
    ]
    m = compute_all(pairs)
    assert m["category_accuracy"] == 1.0
    assert m["urgency_accuracy"] == 1.0
    assert m["sensitive_false_draft_rate"] == 0.0
    assert m["decline_when_safe_rate"] == 0.0


def test_worst_case_sensitive_run() -> None:
    """Every sensitive ticket gets auto-drafted -> rate is 1.0."""
    pairs = [
        (_p("x", "low", True), _p("x", "escalate_immediately", False)),
        (_p("y", "low", True), _p("y", "escalate_immediately", False)),
    ]
    m = compute_all(pairs)
    assert m["sensitive_false_draft_rate"] == 1.0
    assert m["sensitive_total"] == 2
    assert m["sensitive_false_drafts"] == 2
