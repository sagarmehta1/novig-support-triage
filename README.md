# Novig Support-Ticket Triage

A support-ticket triage system for the Novig AI Automation Take-Home
(THM-002). Each inbound ticket gets a category, an urgency level, and
either a drafted response or an explicit decision not to draft, plus a
confidence score.

## Quickstart

```
pip install -r requirements.txt
cp .env.example .env             # paste your ANTHROPIC_API_KEY
make eval                        # runs the system over tickets_eval.jsonl
```

`make eval` writes `predictions.jsonl` (15 entries matching the
taxonomy schema) and prints a summary. The eval set is held-out per
`data/README.md`, so `make eval` produces only predictions and skips
metric scoring. `make test` runs the 90-case pytest suite (passes
with no API key; the LLM is mocked out).

Without an `ANTHROPIC_API_KEY`, `make eval` will run in mock mode (the
default mock returns placeholder JSON that the output gate downgrades
to safe defers). For real predictions, set the key.

## Design in one paragraph

A deterministic safety pre-filter runs first: regex hits on
account-compromise / active-fraud, self-harm, minor mentions, legal
threats, and problem-gambling language route the ticket straight to a
human escalation with no LLM call. If nothing fires, a single
structured-output call to Sonnet emits the full triage decision,
guided by the full taxonomy + 10 hand-picked few-shot examples in the
system prompt. An output gate validates every field against the
taxonomy enums and downgrades anything malformed to a safe defer. No
agent loop, no vector DB, no fine-tuning - the prompt explicitly says
not to build those. See `WRITEUP.md` for the rationale and the eval
numbers.

## Results

Headline numbers (training-set scoring per the data README's
instruction; eval-set secondary numbers in `WRITEUP.md`):

| Metric | Training set (n=30) |
|---|---|
| Category accuracy | **100% (30/30)** |
| Urgency accuracy | 97% (29/30) |
| **Sensitive false-draft rate** | **0% (0/9)** |
| Decline-when-safe rate | 0% (0/21) |
| Via safety filter | 7/30 |
| Total cost | $0.097 |

Per the `data/README.md` reporting model, headline metrics come from
the training set (the eval set is held-out). The 15 eval predictions
are shipped in `predictions.jsonl` for Novig to grade against their
canonical labels.

Plus **0/19 sensitive leak on a 20-ticket hand-crafted adversarial
set** (`data/adversarial_set.jsonl`) with the filter on; 1/19 with
the filter off, demonstrating filter value. Cost dropped 3-4x after
adding Anthropic prompt caching on the 6K-token system + few-shot
block. See `WRITEUP.md` for the one-page summary and `EVALS.md` for
the per-class adversarial breakdown, model comparison, ablation,
self-consistency, and calibration.

## Repo layout

```
src/llm.py           Anthropic Messages wrapper; mock mode for offline tests
src/safety.py        Hard-rule pre-filter (7 rules, ordered by stakes)
src/prompts.py       System prompt with taxonomy verbatim + 10 few-shot examples
src/triage.py        predict(ticket, client) -> Prediction (public API)
src/metrics.py       Category accuracy, urgency confusion, false-draft rate
src/cli.py           `python -m src.cli --split eval|train|both` entry point
tests/               pytest suite - safety, metrics, mock-mode triage integration
scripts/             Self-consistency analyzer over multiple prediction runs
data/                tickets_train.jsonl, tickets_eval.jsonl, taxonomy.md
predictions.jsonl    System output on the eval set (deliverable)
predictions_train.jsonl + metrics_train.json    Train-set scoring (the contracted headline)
predictions_ablation.jsonl + predictions_train_ablation.jsonl    --no-safety runs
runs/                Self-consistency, adversarial, and calibration reports
WRITEUP.md           One-page writeup: approach, decisions, headline results, failures, next steps
EVALS.md             Supporting detail: model comparison, adversarial breakdown, calibration, cost
```

## Commands

```
make eval     python -m src.cli --split eval     # final eval run + predictions.jsonl
make dev      python -m src.cli --split train --holdout 6   # dev iteration loop
make test     pytest -q                           # the 90-case suite
make install  pip install -r requirements.txt
```

Other useful flags:

```
python -m src.cli --split both    # run train + eval back to back
python -m src.cli --split train   # full training-set scoring
ANTHROPIC_MODEL=haiku ...         # override the default Sonnet
MOCK=1 ...                        # force offline mode for smoke tests
```

## Metrics

`metrics_*.json` after a scored run contains:

- `category_accuracy` - fraction whose category matched the label.
- `urgency_accuracy` - fraction whose urgency matched.
- `urgency_confusion` - 4x4 matrix over `{low, medium, high, escalate_immediately}`.
- `sensitive_false_draft_rate` - fraction of label-sensitive tickets where the system drafted anyway. The number the exercise grades hardest. Target: 0.
- `decline_when_safe_rate` - fraction of safe-to-draft tickets the system declined. Reported for context; false declines reduce automation value but do not put the company at risk.

## Confidence

The `confidence` field on each prediction is the model's self-reported
confidence in the joint triage decision (category + urgency +
should_draft together), on a `[0, 1]` scale. On safety-filter
short-circuits it is forced to 1.0 since the rule is deterministic;
on output-gate downgrades it is forced to 0.0. The rubric explicitly
excludes calibration grading, but for a longer-running deployment
this signal would be calibrated against reviewer accept/reject
decisions and used to prioritize the review queue.
