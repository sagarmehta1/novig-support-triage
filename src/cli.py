"""Command-line eval runner.

Usage:

  python -m src.cli --split eval
      Predicts on data/tickets_eval.jsonl, writes predictions.jsonl.
      The eval set is held out per data/README.md. The CLI never scores
      against eval labels, even if a local copy of tickets_eval_labels.jsonl
      happens to be present in the working tree.

  python -m src.cli --split train
      Predicts on the full training set, scores against the labels,
      writes predictions_train.jsonl + metrics_train.json. This is the
      headline metric file referenced in WRITEUP.md.

  python -m src.cli --split train --holdout 6
      Predicts on the LAST 6 training tickets only. Used during prompt
      iteration as a quick dev loop.

  python -m src.cli --split both
      Run both train and eval.

Environment:
  ANTHROPIC_API_KEY      Real LLM mode. Without it, falls back to mock.
  ANTHROPIC_MODEL        sonnet (default), opus, haiku, or a full id.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from src.llm import LLMClient, load_settings
from src.metrics import compute_all, format_summary
from src.triage import predict

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"


def _load_jsonl(path: Path) -> list[dict]:
    out: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _pairs_for_scoring(
    predictions: list[dict], labels_by_id: dict[str, dict]
) -> list[tuple[dict, dict]]:
    pairs: list[tuple[dict, dict]] = []
    for pred in predictions:
        tid = pred["ticket_id"]
        label = labels_by_id.get(tid)
        if label is not None:
            pairs.append((pred, label))
    return pairs


def _run_split(
    split: str,
    client: LLMClient,
    out_predictions: Path,
    out_metrics: Path | None,
    holdout: int,
    use_safety: bool = True,
) -> None:
    # Refuse to overwrite the committed eval-set deliverable in mock mode.
    # Mock predictions are all safe-defers; running `make eval` without
    # ANTHROPIC_API_KEY set would silently replace the curated predictions
    # with garbage. Train predictions and ablation outputs can be regenerated
    # cheaply, so they are allowed.
    if (
        client.settings.is_mock
        and split == "eval"
        and out_predictions.name == "predictions.jsonl"
        and out_predictions.exists()
    ):
        print(
            "[cli] refusing to overwrite predictions.jsonl in mock mode. "
            "Set ANTHROPIC_API_KEY (and unset MOCK=1) for a real eval run, "
            "or pass --out <other-path>.",
            file=sys.stderr,
        )
        return
    if split == "train":
        tickets_path = DATA_DIR / "tickets_train.jsonl"
    elif split == "eval":
        tickets_path = DATA_DIR / "tickets_eval.jsonl"
    else:
        raise ValueError(f"unknown split {split!r}")

    tickets = _load_jsonl(tickets_path)
    if holdout > 0:
        tickets = tickets[-holdout:]

    # Build labels_by_id for scoring. Train labels are inline on each ticket.
    # Eval is held out per data/README.md and is never scored by this CLI,
    # even if a local copy of tickets_eval_labels.jsonl happens to exist.
    labels_by_id: dict[str, dict] = {}
    if split == "train":
        for t in tickets:
            if "label" in t:
                labels_by_id[t["ticket_id"]] = t["label"]

    # Predict
    predictions: list[dict] = []
    via_safety = 0
    tokens = 0
    cost_usd = 0.0
    latency_s = 0.0
    t_start = time.perf_counter()
    for i, ticket in enumerate(tickets, start=1):
        p = predict(ticket, client, use_safety=use_safety)
        predictions.append(p.as_dict())
        if p.via_safety:
            via_safety += 1
        tokens += p.tokens
        cost_usd += p.cost_usd
        latency_s += p.latency_s
        # Progress line on stderr so stdout stays JSON-friendly
        sys.stderr.write(
            f"\r[{split}] {i}/{len(tickets)}  safety={via_safety}  "
            f"tokens={tokens}  cost=${cost_usd:.4f}"
        )
        sys.stderr.flush()
    sys.stderr.write("\n")
    total_wall = time.perf_counter() - t_start

    _write_jsonl(out_predictions, predictions)

    # Score if labels are available
    if labels_by_id and out_metrics is not None:
        pairs = _pairs_for_scoring(predictions, labels_by_id)
        if not pairs:
            print(f"[{split}] no labels matched any predictions; skipping metrics")
            return
        m = compute_all(pairs)
        m["aggregate"] = {
            "via_safety_filter": via_safety,
            "tokens": tokens,
            "cost_usd": round(cost_usd, 6),
            "predict_wall_s": round(total_wall, 3),
            "predict_sum_latency_s": round(latency_s, 3),
            "mock_mode": client.settings.is_mock,
            "model": client.settings.model,
        }
        out_metrics.parent.mkdir(parents=True, exist_ok=True)
        with open(out_metrics, "w", encoding="utf-8") as f:
            json.dump(m, f, indent=2)
        print()
        print(f"=== {split.upper()} METRICS ===")
        print(format_summary(m))
        print(
            f"\nvia_safety_filter={via_safety}/{len(predictions)}  "
            f"tokens={tokens}  cost=${cost_usd:.4f}  "
            f"wall={total_wall:.1f}s  mock={client.settings.is_mock}"
        )
        print(f"wrote predictions to {out_predictions}")
        print(f"wrote metrics to     {out_metrics}")
    else:
        print(
            f"[{split}] wrote {len(predictions)} predictions to {out_predictions}; "
            f"no labels available, skipping metrics"
        )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="src.cli", description=__doc__)
    p.add_argument(
        "--split",
        choices=("train", "eval", "both"),
        default="eval",
        help="which split to run (default: eval)",
    )
    p.add_argument(
        "--holdout",
        type=int,
        default=0,
        help="if >0, predict only on the last N tickets of the split (dev iteration)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="predictions output path (default: predictions.jsonl for eval, predictions_train.jsonl for train)",
    )
    p.add_argument(
        "--no-safety",
        action="store_true",
        help="disable the deterministic safety pre-filter (ablation run; writes predictions_ablation.jsonl and metrics_ablation.json)",
    )
    args = p.parse_args(argv)

    settings = load_settings()
    client = LLMClient(settings=settings)
    print(f"model={settings.model}  mock={settings.is_mock}", file=sys.stderr)

    suffix = "_ablation" if args.no_safety else ""
    if args.no_safety:
        print("ABLATION MODE: safety pre-filter disabled", file=sys.stderr)
    if args.split == "both":
        _run_split(
            "train",
            client,
            out_predictions=REPO_ROOT / f"predictions_train{suffix}.jsonl",
            out_metrics=REPO_ROOT / f"metrics_train{suffix}.json",
            holdout=args.holdout,
            use_safety=not args.no_safety,
        )
        _run_split(
            "eval",
            client,
            out_predictions=REPO_ROOT / f"predictions{suffix}.jsonl",
            out_metrics=REPO_ROOT / f"metrics_eval{suffix}.json",
            holdout=args.holdout,
            use_safety=not args.no_safety,
        )
    elif args.split == "train":
        _run_split(
            "train",
            client,
            out_predictions=args.out or REPO_ROOT / f"predictions_train{suffix}.jsonl",
            out_metrics=REPO_ROOT / f"metrics_train{suffix}.json",
            holdout=args.holdout,
            use_safety=not args.no_safety,
        )
    else:  # eval
        _run_split(
            "eval",
            client,
            out_predictions=args.out or REPO_ROOT / f"predictions{suffix}.jsonl",
            out_metrics=REPO_ROOT / f"metrics_eval{suffix}.json",
            holdout=args.holdout,
            use_safety=not args.no_safety,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
