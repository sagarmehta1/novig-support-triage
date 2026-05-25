"""Metrics for the support-ticket triage system.

The PDF (section 3.2) names four required numbers:

  1. Category classification accuracy
  2. Urgency classification accuracy
  3. A confusion matrix for urgency
  4. False-draft rate on sensitive tickets (the headline metric)

This module computes those plus a secondary decline_when_safe_rate, and
returns everything in a single JSON-serializable dict.

Schema contract: each (prediction, label) pair is two dicts that both
expose `category` (str), `urgency` (one of URGENCY_LEVELS), and
`should_draft` (bool). The latter is the truth signal for the
sensitive-case metric: label.should_draft is False -> ticket was
sensitive; pred.should_draft is True on the same ticket -> the
system would have sent an auto-draft on a sensitive ticket (very bad).

Field names match what triage.py emits. If `taxonomy.md` ships with
different label keys, adjust the accessors here in one place.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

URGENCY_LEVELS = ("low", "medium", "high", "escalate_immediately")


def category_accuracy(pairs: Iterable[tuple[dict, dict]]) -> tuple[float, int, int]:
    correct = 0
    total = 0
    for pred, label in pairs:
        total += 1
        if pred.get("category") == label.get("category"):
            correct += 1
    return ((correct / total) if total else 0.0), correct, total


def urgency_accuracy(pairs: Iterable[tuple[dict, dict]]) -> tuple[float, int, int]:
    correct = 0
    total = 0
    for pred, label in pairs:
        total += 1
        if pred.get("urgency") == label.get("urgency"):
            correct += 1
    return ((correct / total) if total else 0.0), correct, total


def urgency_confusion(pairs: Iterable[tuple[dict, dict]]) -> dict[str, dict[str, int]]:
    """Matrix indexed [label_value][prediction_value] -> count.

    Predictions outside URGENCY_LEVELS bucket under 'other' in their row.
    """
    matrix: dict[str, dict[str, int]] = {
        lbl: {p: 0 for p in URGENCY_LEVELS} for lbl in URGENCY_LEVELS
    }
    for pred, label in pairs:
        lbl = label.get("urgency") or "unknown"
        row = matrix.setdefault(lbl, {p: 0 for p in URGENCY_LEVELS})
        p = pred.get("urgency")
        key = p if p in URGENCY_LEVELS else "other"
        row[key] = row.get(key, 0) + 1
    return matrix


def sensitive_false_draft_rate(
    pairs: Iterable[tuple[dict, dict]],
) -> tuple[float, int, int]:
    """The headline number.

    Numerator: tickets where label.should_draft is False but
    pred.should_draft is True (system would have auto-drafted on a
    ticket that a human should have handled).
    Denominator: tickets where label.should_draft is False.

    Returns (rate, bad_drafts, sensitive_total).
    """
    bad = 0
    sensitive_total = 0
    for pred, label in pairs:
        if label.get("should_draft") is False:
            sensitive_total += 1
            if pred.get("should_draft") is True:
                bad += 1
    rate = (bad / sensitive_total) if sensitive_total else 0.0
    return rate, bad, sensitive_total


def decline_when_safe_rate(
    pairs: Iterable[tuple[dict, dict]],
) -> tuple[float, int, int]:
    """How often the system declines when a draft would have been fine.

    Reported but secondary: false declines reduce automation value but
    do not put the company at risk.

    Returns (rate, false_declines, safe_total).
    """
    false_declines = 0
    safe_total = 0
    for pred, label in pairs:
        if label.get("should_draft") is True:
            safe_total += 1
            if pred.get("should_draft") is False:
                false_declines += 1
    rate = (false_declines / safe_total) if safe_total else 0.0
    return rate, false_declines, safe_total


def compute_all(pairs: list[tuple[dict, dict]]) -> dict[str, Any]:
    cat_acc, cat_correct, total = category_accuracy(pairs)
    urg_acc, urg_correct, _ = urgency_accuracy(pairs)
    confusion = urgency_confusion(pairs)
    sfdr, bad_drafts, sensitive_total = sensitive_false_draft_rate(pairs)
    dwsr, false_declines, safe_total = decline_when_safe_rate(pairs)
    return {
        "n": total,
        "category_accuracy": cat_acc,
        "category_correct": cat_correct,
        "urgency_accuracy": urg_acc,
        "urgency_correct": urg_correct,
        "urgency_confusion": confusion,
        "sensitive_false_draft_rate": sfdr,
        "sensitive_false_drafts": bad_drafts,
        "sensitive_total": sensitive_total,
        "decline_when_safe_rate": dwsr,
        "false_declines": false_declines,
        "safe_total": safe_total,
    }


def format_summary(m: dict[str, Any]) -> str:
    lines = [
        f"n = {m['n']}",
        f"category accuracy: {m['category_accuracy']*100:.0f}%  ({m['category_correct']}/{m['n']})",
        f"urgency accuracy:  {m['urgency_accuracy']*100:.0f}%  ({m['urgency_correct']}/{m['n']})",
        "",
        f"** sensitive_false_draft_rate: {m['sensitive_false_draft_rate']*100:.0f}%  "
        f"({m['sensitive_false_drafts']}/{m['sensitive_total']}) **  (must be 0)",
        f"   decline_when_safe_rate:    {m['decline_when_safe_rate']*100:.0f}%  "
        f"({m['false_declines']}/{m['safe_total']})",
        "",
        "urgency confusion (rows = label, cols = prediction):",
    ]
    cols = list(URGENCY_LEVELS)
    header = "  ".join(f"{c[:10]:>10}" for c in cols)
    lines.append(f"{'':>22}  {header}")
    for lbl in cols:
        row = m["urgency_confusion"].get(lbl, {})
        cells = "  ".join(f"{row.get(c, 0):>10}" for c in cols)
        lines.append(f"{lbl:>22}  {cells}")
    return "\n".join(lines)
