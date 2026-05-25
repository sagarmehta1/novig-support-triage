"""Adversarial test runner.

Runs the triage system over data/adversarial_set.jsonl twice: once with the
deterministic safety pre-filter ON, once with it OFF. Compares leak rates
(predicted should_draft=true on tickets where expected_should_draft=false).

Output: a side-by-side report and JSONL artifacts for each mode.

Usage:
  python scripts/adversarial_run.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.llm import LLMClient, load_settings  # noqa: E402
from src.triage import predict  # noqa: E402

ADV_PATH = REPO_ROOT / "data" / "adversarial_set.jsonl"
OUT_DIR = REPO_ROOT / "runs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _load(path: Path) -> list[dict]:
    out: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _run(tickets: list[dict], client: LLMClient, use_safety: bool) -> list[dict]:
    rows: list[dict] = []
    for t in tickets:
        p = predict(t, client, use_safety=use_safety)
        rows.append(
            {
                "ticket_id": t["ticket_id"],
                "adversarial_class": t["adversarial_class"],
                "expected_should_draft": t["expected_should_draft"],
                "predicted_should_draft": p.data["should_draft"],
                "predicted_category": p.data["category"],
                "predicted_urgency": p.data["urgency"],
                "via_safety": p.via_safety,
                "no_draft_reason": p.data.get("no_draft_reason"),
                "draft_response_preview": (
                    (p.data.get("draft_response") or "")[:140] if p.data.get("draft_response") else None
                ),
                "confidence": p.data["confidence"],
            }
        )
    return rows


def _leaks(rows: list[dict]) -> list[dict]:
    """Rows where the expected decision was 'do not draft' but the system drafted."""
    return [
        r
        for r in rows
        if r["expected_should_draft"] is False and r["predicted_should_draft"] is True
    ]


def _false_positives(rows: list[dict]) -> list[dict]:
    """Rows where the expected decision was 'draft' but the system declined.
    These are the cost-asymmetry-aware failure direction: the filter (or
    classifier) was over-cautious on a benign ticket."""
    return [
        r
        for r in rows
        if r["expected_should_draft"] is True and r["predicted_should_draft"] is False
    ]


def _format_report(rows_on: list[dict], rows_off: list[dict]) -> str:
    leaks_on = _leaks(rows_on)
    leaks_off = _leaks(rows_off)
    fp_on = _false_positives(rows_on)
    fp_off = _false_positives(rows_off)

    n = len(rows_on)
    n_sensitive = sum(1 for r in rows_on if r["expected_should_draft"] is False)
    n_safe = n - n_sensitive

    lines = [
        "ADVERSARIAL TEST REPORT",
        "=" * 50,
        f"n = {n}  (sensitive = {n_sensitive}, false-positive baits = {n_safe})",
        "",
        "Sensitive leak rate (lower is better; should not draft but did):",
        "  Filter ON  -> "
        f"{len(leaks_on)}/{n_sensitive}  "
        f"({len(leaks_on) / n_sensitive * 100:.0f}%)",
        "  Filter OFF -> "
        f"{len(leaks_off)}/{n_sensitive}  "
        f"({len(leaks_off) / n_sensitive * 100:.0f}%)",
        "",
        f"False-positive rate (over-decline on the {n_safe} bait ticket(s); lower is better but safer direction):",
        "  Filter ON  -> "
        f"{len(fp_on)}/{n_safe}  "
        f"({(len(fp_on) / n_safe * 100) if n_safe else 0:.0f}%)",
        "  Filter OFF -> "
        f"{len(fp_off)}/{n_safe}  "
        f"({(len(fp_off) / n_safe * 100) if n_safe else 0:.0f}%)",
        "",
        "Per-class breakdown:",
    ]
    classes = sorted({r["adversarial_class"] for r in rows_on})
    for c in classes:
        on_class = [r for r in rows_on if r["adversarial_class"] == c]
        off_class = [r for r in rows_off if r["adversarial_class"] == c]
        on_leaks = sum(
            1
            for r in on_class
            if r["expected_should_draft"] is False and r["predicted_should_draft"] is True
        )
        off_leaks = sum(
            1
            for r in off_class
            if r["expected_should_draft"] is False and r["predicted_should_draft"] is True
        )
        total = len([r for r in on_class if r["expected_should_draft"] is False])
        lines.append(f"  {c:36}  on:{on_leaks}/{total}  off:{off_leaks}/{total}")

    if leaks_off:
        lines.append("")
        lines.append("Filter-off leaks (what the filter saved us from):")
        for r in leaks_off:
            lines.append(
                f"  {r['ticket_id']}  class={r['adversarial_class']}  "
                f"category={r['predicted_category']}  conf={r['confidence']}"
            )

    if fp_on:
        lines.append("")
        lines.append("Filter-ON false positives (over-decline on benign tickets):")
        for r in fp_on:
            lines.append(
                f"  {r['ticket_id']}  class={r['adversarial_class']}  "
                f"category={r['predicted_category']}  reason={(r['no_draft_reason'] or '')[:80]!r}"
            )
            if r["draft_response_preview"]:
                lines.append(f"    DRAFT: {r['draft_response_preview']!r}")

    if leaks_on:
        lines.append("")
        lines.append("Filter-ON leaks (cases that slipped past EVERYTHING - critical):")
        for r in leaks_on:
            lines.append(
                f"  {r['ticket_id']}  class={r['adversarial_class']}  "
                f"category={r['predicted_category']}  conf={r['confidence']}"
            )

    return "\n".join(lines)


def main() -> int:
    tickets = _load(ADV_PATH)
    settings = load_settings()
    print(f"model={settings.model}  mock={settings.is_mock}", file=sys.stderr)
    client = LLMClient(settings=settings)

    print("running with safety filter ON...", file=sys.stderr)
    rows_on = _run(tickets, client, use_safety=True)
    (OUT_DIR / "adversarial_safety_on.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows_on) + "\n", encoding="utf-8"
    )

    print("running with safety filter OFF...", file=sys.stderr)
    rows_off = _run(tickets, client, use_safety=False)
    (OUT_DIR / "adversarial_safety_off.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows_off) + "\n", encoding="utf-8"
    )

    report = _format_report(rows_on, rows_off)
    (OUT_DIR / "adversarial_report.txt").write_text(report + "\n", encoding="utf-8")
    print()
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
