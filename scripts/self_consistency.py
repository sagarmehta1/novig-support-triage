"""Self-consistency analysis.

Loads N prediction runs over the same ticket set (which differ because
Sonnet's default sampling is non-deterministic) and reports how often
the runs agree per ticket and per field.

The point of this analysis is to surface the value of the deterministic
safety pre-filter: on safety-triggered tickets, the filter pins the
prediction to a fixed shortcut regardless of LLM sampling noise. On
LLM-only runs, the same tickets can vary across calls. If even one of
N runs misses a sensitive ticket, the filter prevents that failure mode
from ever reaching production.

Usage:
  python scripts/self_consistency.py runs/eval_a.jsonl runs/eval_b.jsonl runs/eval_c.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def load(path: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                p = json.loads(line)
                out[p["ticket_id"]] = p
    return out


def main(paths: list[str]) -> int:
    if len(paths) < 2:
        print("usage: python scripts/self_consistency.py run_a.jsonl run_b.jsonl [run_c.jsonl ...]")
        return 1

    runs = [load(p) for p in paths]
    n_runs = len(runs)
    tids = sorted(set().union(*(r.keys() for r in runs)))
    n_tickets = len(tids)

    print(f"self-consistency over {n_runs} runs, {n_tickets} tickets each\n")
    print(f"  inputs: {', '.join(Path(p).name for p in paths)}\n")

    fields = ("category", "urgency", "should_draft")
    unanimous_all = 0
    field_unanimous = {f: 0 for f in fields}
    disagreements: list[tuple[str, dict[str, set]]] = []

    for tid in tids:
        per_field = {f: set() for f in fields}
        for r in runs:
            if tid not in r:
                continue
            for f in fields:
                per_field[f].add(r[tid].get(f))
        ticket_unanimous = True
        for f in fields:
            if len(per_field[f]) <= 1:
                field_unanimous[f] += 1
            else:
                ticket_unanimous = False
        if ticket_unanimous:
            unanimous_all += 1
        else:
            disagreements.append((tid, per_field))

    print(f"unanimous across all three fields on every run: {unanimous_all}/{n_tickets} tickets")
    for f in fields:
        print(f"  unanimous on {f:14}: {field_unanimous[f]}/{n_tickets}")

    if disagreements:
        print(f"\ndisagreements ({len(disagreements)} ticket(s)):")
        for tid, pf in disagreements:
            print(f"  {tid}:")
            for f in fields:
                if len(pf[f]) > 1:
                    print(f"    {f}: {sorted(pf[f], key=str)}")
    else:
        print("\nall runs unanimous on all fields.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
