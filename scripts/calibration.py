"""Confidence calibration analysis.

Buckets predictions by confidence and reports accuracy per bucket. A
well-calibrated system has bucket_accuracy approximately equal to
bucket_midpoint (predictions at confidence=0.7 should be correct 70%
of the time).

Usage (training set; eval is held out per data/README.md):
  python scripts/calibration.py --train --labels data/tickets_train.jsonl predictions_train.jsonl
"""

from __future__ import annotations

import argparse
import json


def _load_jsonl(path: str) -> list[dict]:
    out: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _labels(path: str, train: bool) -> dict[str, dict]:
    rows = _load_jsonl(path)
    if train:
        return {r["ticket_id"]: r["label"] for r in rows if "label" in r}
    return {r["ticket_id"]: r for r in rows}


def _correct(pred: dict, label: dict) -> bool:
    """Joint correctness: category + urgency + should_draft all match."""
    return (
        pred["category"] == label["category"]
        and pred["urgency"] == label["urgency"]
        and pred["should_draft"] == label["should_draft"]
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--labels", required=True)
    p.add_argument("--train", action="store_true")
    p.add_argument("predictions")
    args = p.parse_args()

    preds = _load_jsonl(args.predictions)
    labels = _labels(args.labels, args.train)

    bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]
    bin_counts = [0] * len(bins)
    bin_correct = [0] * len(bins)

    for pred in preds:
        c = pred.get("confidence", 0.5)
        for i, (lo, hi) in enumerate(bins):
            if lo <= c < hi:
                bin_counts[i] += 1
                if _correct(pred, labels.get(pred["ticket_id"], {})):
                    bin_correct[i] += 1
                break

    print(f"calibration on {len(preds)} predictions")
    print()
    print(f"{'bucket':<14} {'n':>4} {'correct':>8} {'accuracy':>10} {'expected':>10}")
    print("-" * 50)
    for i, (lo, hi) in enumerate(bins):
        n = bin_counts[i]
        c = bin_correct[i]
        acc = (c / n) if n else 0.0
        mid = (lo + min(hi, 1.0)) / 2
        bar_len = int(acc * 20)
        bar = "#" * bar_len + "." * (20 - bar_len)
        print(
            f"[{lo:.1f}, {hi if hi <= 1 else 1.0:.1f}){' ' * 4}"
            f" {n:>4} {c:>8} {acc * 100:>8.0f}% {mid * 100:>8.0f}%  {bar}"
        )

    # Brier-like: sum (confidence - correct_indicator)^2 / n
    brier = 0.0
    n_total = 0
    for pred in preds:
        c = pred.get("confidence", 0.5)
        is_correct = (
            1.0 if _correct(pred, labels.get(pred["ticket_id"], {})) else 0.0
        )
        brier += (c - is_correct) ** 2
        n_total += 1
    if n_total:
        brier /= n_total
        print()
        print(f"Brier score: {brier:.4f}  (0 = perfect, 0.25 = always 0.5)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
