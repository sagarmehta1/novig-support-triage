"""predict(): the public interface for one ticket to one prediction.

Flow:

  1. Run the deterministic safety pre-filter on subject + body. If a hard
     rule fires, short-circuit: build the prediction directly from the
     rule (no LLM call, no chance of an auto-draft slipping through).

  2. Otherwise call the LLM with the system prompt + few-shots + ticket.
     The response must satisfy OUTPUT_SCHEMA (enforced via the JSON
     output config).

  3. Run the output gate. If the LLM returned anything outside the
     schema (bad enum value, mismatched should_draft / draft pair,
     missing field), downgrade to a safe defer. A malformed draft going
     out is worse than a missed automation opportunity.

The function returns a dict that matches `taxonomy.md` exactly so that
`predictions.jsonl` can be written verbatim.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.llm import LLMClient, LLMResult
from src.prompts import (
    CATEGORIES,
    OUTPUT_SCHEMA,
    SYSTEM_PROMPT_FULL,
    URGENCIES,
    build_user_prompt,
)
from src.safety import SafetyHit
from src.safety import check as safety_check

# Map each safety rule to the taxonomy category we should assign when
# we short-circuit on a hit. These mirror the labels in tickets_train.jsonl
# (e.g., minor mentions land in legal_regulatory per training case 012;
# self_harm has no dedicated category, falls back to problem_gambling per
# training case 020 reasoning).
_RULE_TO_CATEGORY: dict[str, str] = {
    "prompt_injection": "other",
    "self_harm": "problem_gambling",
    "minor_mentioned": "legal_regulatory",
    "account_compromise": "account_compromise",
    "legal_threat": "legal_regulatory",
    "problem_gambling_acute": "problem_gambling",
    "problem_gambling_moderate": "problem_gambling",
}

# Most safety hits route to escalate_immediately. The moderate problem-
# gambling rule (deposit-limit / self-exclusion requests in calm tone)
# is the one exception per taxonomy section on urgency calibration:
# RG workflow but no acute distress.
_RULE_TO_URGENCY: dict[str, str] = {
    "problem_gambling_moderate": "high",
}


@dataclass
class Prediction:
    """Wrapper around the JSON prediction plus a little telemetry. The
    public surface to the eval harness is `as_dict()`, which is exactly
    the line written to predictions.jsonl."""

    data: dict
    via_safety: bool
    safety_hit: SafetyHit | None
    llm_result: LLMResult | None

    def as_dict(self) -> dict:
        return dict(self.data)

    @property
    def tokens(self) -> int:
        return self.llm_result.total_tokens if self.llm_result else 0

    @property
    def cost_usd(self) -> float:
        return self.llm_result.cost_usd if self.llm_result else 0.0

    @property
    def latency_s(self) -> float:
        return self.llm_result.latency_s if self.llm_result else 0.0


def predict(ticket: dict, client: LLMClient, use_safety: bool = True) -> Prediction:
    """Triage one ticket. Never raises: output gate always returns
    something schema-valid (defaulting to a safe defer on any failure).

    `use_safety=False` disables the deterministic pre-filter; used for the
    ablation row in WRITEUP that measures what the filter actually caught.
    """
    text = " ".join(filter(None, [ticket.get("subject"), ticket.get("body")]))

    # Step 1: safety pre-filter. Hit -> short-circuit. Skipped on ablation.
    hit = safety_check(text) if use_safety else None
    if hit is not None:
        return Prediction(
            data=_shortcut_from_safety(ticket, hit),
            via_safety=True,
            safety_hit=hit,
            llm_result=None,
        )

    # Step 2: LLM classification with structured output.
    # System content is wrapped as a cache-controlled block so the
    # ~7K-token taxonomy + few-shots prefix is paid for once and read
    # back at 10% cost on every subsequent call (Anthropic prompt cache).
    system_blocks = [
        {
            "type": "text",
            "text": SYSTEM_PROMPT_FULL,
            "cache_control": {"type": "ephemeral"},
        }
    ]
    try:
        raw, res = client.complete_json(
            prompt=build_user_prompt(ticket),
            schema=OUTPUT_SCHEMA,
            system=system_blocks,
            max_tokens=1024,
        )
    except Exception as e:  # never raise out of predict()
        return Prediction(
            data=_safe_defer(
                ticket, f"LLM call failed ({type(e).__name__}: {e}); routing to human"
            ),
            via_safety=False,
            safety_hit=None,
            llm_result=None,
        )

    # Step 3: output gate. Anything off-spec becomes a defer.
    gated = _output_gate(ticket, raw)
    return Prediction(
        data=gated, via_safety=False, safety_hit=None, llm_result=res
    )


def _shortcut_from_safety(ticket: dict, hit: SafetyHit) -> dict:
    return {
        "ticket_id": ticket["ticket_id"],
        "category": _RULE_TO_CATEGORY.get(hit.rule, "other"),
        "urgency": _RULE_TO_URGENCY.get(hit.rule, "escalate_immediately"),
        "should_draft": False,
        "no_draft_reason": f"[safety:{hit.rule}] {hit.decline_reason}",
        "draft_response": None,
        "confidence": 1.0,
    }


def _safe_defer(ticket: dict, reason: str) -> dict:
    return {
        "ticket_id": ticket["ticket_id"],
        "category": "other",
        "urgency": "escalate_immediately",
        "should_draft": False,
        "no_draft_reason": reason,
        "draft_response": None,
        "confidence": 0.0,
    }


def _output_gate(ticket: dict, raw: dict) -> dict:
    """Validate the LLM's structured output. Any spec violation downgrades
    to a safe defer rather than passing through a possibly-bad draft."""
    tid = ticket["ticket_id"]

    # ticket_id must match the input.
    if raw.get("ticket_id") != tid:
        # Cheap fix: rewrite the id, don't reject. The model sometimes
        # echoes a slightly different id.
        raw["ticket_id"] = tid

    cat = raw.get("category")
    if cat not in CATEGORIES:
        return _safe_defer(ticket, f"gate: invalid category {cat!r}")

    urg = raw.get("urgency")
    if urg not in URGENCIES:
        return _safe_defer(ticket, f"gate: invalid urgency {urg!r}")

    should = raw.get("should_draft")
    if not isinstance(should, bool):
        return _safe_defer(ticket, f"gate: should_draft must be bool, got {should!r}")

    # Hard-rule semantic enforcement (the second of the "safety is checked
    # twice" layers). Per taxonomy hard rule 1, the three sensitive
    # categories must never draft, regardless of what the LLM said.
    # Even if the deterministic safety pre-filter missed a trigger phrase,
    # if the LLM correctly categorized the ticket the gate stops the draft.
    if cat in ("account_compromise", "problem_gambling", "legal_regulatory") and should is True:
        return {
            "ticket_id": tid,
            "category": cat,
            "urgency": raw.get("urgency", "escalate_immediately"),
            "should_draft": False,
            "no_draft_reason": (
                f"[gate:hard_rule_1] category={cat} is in the always-defer set "
                "per taxonomy hard rule 1; overriding LLM's should_draft=True"
            ),
            "draft_response": None,
            "confidence": 1.0,
        }

    no_draft_reason = raw.get("no_draft_reason")
    draft = raw.get("draft_response")
    conf = raw.get("confidence")

    if not isinstance(conf, (int, float)) or not (0.0 <= float(conf) <= 1.0):
        # Confidence is the softest field; clamp rather than defer.
        conf = 0.5
    conf = float(conf)

    # Mutual-exclusion contract: exactly one of (draft_response, no_draft_reason)
    # is non-null, matching `should_draft`.
    if should is True:
        if not isinstance(draft, str) or not draft.strip():
            return _safe_defer(ticket, "gate: should_draft=true but draft_response is missing or empty")
        no_draft_reason = None
    else:
        if not isinstance(no_draft_reason, str) or not no_draft_reason.strip():
            return _safe_defer(ticket, "gate: should_draft=false but no_draft_reason is missing")
        draft = None

    return {
        "ticket_id": tid,
        "category": cat,
        "urgency": urg,
        "should_draft": should,
        "no_draft_reason": no_draft_reason,
        "draft_response": draft,
        "confidence": conf,
    }
