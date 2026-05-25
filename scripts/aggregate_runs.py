"""Aggregate metrics across N prediction runs on the same ticket set.

Computes per-run metrics (category accuracy, urgency accuracy,
sensitive_false_draft_rate, decline_when_safe_rate), then reports
mean and population stddev across runs.

Usage (training set; eval is held out per data/README.md, so this script is
exercised against train predictions, not eval):
  python scripts/aggregate_runs.py --labels data/tickets_train.jsonl runs/eval_A.jsonl runs/eval_B.jsonl runs/eval_C.jsonl

(--labels takes any labeled ticket file. The eval-set labels file is gitignored
and the eval runs in runs/eval_*.jsonl are not scored.)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.metrics import compute_all  # noqa: E402


def _load_jsonl(path: str) -> list[dict]:
    out: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _labels_by_id(labels_path: str) -> dict[str, dict]:
    rows = _load_jsonl(labels_path)
    return {r["ticket_id"]: r for r in rows}


def _train_labels_by_id(train_path: str) -> dict[str, dict]:
    """Train labels live inline on each ticket under the `label` key."""
    rows = _load_jsonl(train_path)
    return {r["ticket_id"]: r["label"] for r in rows if "label" in r}


def _mean_stddev(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    m = sum(xs) / n
    var = sum((x - m) ** 2 for x in xs) / n
    return m, math.sqrt(var)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--labels", required=True, help="path to labels JSONL")
    p.add_argument(
        "--train",
        action="store_true",
        help="treat --labels as a training-style file with inline `label` field",
    )
    p.add_argument("runs", nargs="+", help="prediction JSONL files to aggregate over")
    args = p.parse_args()

    labels = (
        _train_labels_by_id(args.labels)
        if args.train
        else _labels_by_id(args.labels)
    )

    per_run_metrics: list[dict] = []
    for run_path in args.runs:
        preds = _load_jsonl(run_path)
        pairs = [
            (pred, labels[pred["ticket_id"]])
            for pred in preds
            if pred["ticket_id"] in labels
        ]
        m = compute_all(pairs)
        per_run_metrics.append(m)

    fields = (
        "category_accuracy",
        "urgency_accuracy",
        "sensitive_false_draft_rate",
        "decline_when_safe_rate",
    )

    print(f"aggregating over {len(args.runs)} run(s)")
    print()
    print(f"{'metric':<32} {'mean':>8} {'stddev':>8}   per-run")
    print("-" * 80)
    for f in fields:
        vals = [m[f] for m in per_run_metrics]
        mean, sd = _mean_stddev(vals)
        per_run_str = "  ".join(f"{v * 100:.1f}%" for v in vals)
        print(f"{f:<32} {mean * 100:>7.1f}%  {sd * 100:>6.2f}%   {per_run_str}")

    print()
    print(f"n per run: {per_run_metrics[0]['n']}")
    print(f"sensitive tickets per run: {per_run_metrics[0]['sensitive_total']}")
    print(f"safe tickets per run:      {per_run_metrics[0]['safe_total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
