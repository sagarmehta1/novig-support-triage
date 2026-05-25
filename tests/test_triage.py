"""Integration tests for the predict() pipeline in mock mode.

Covers:
- safety pre-filter short-circuit (no LLM call)
- happy-path LLM response that the output gate accepts
- output gate downgrades on bad category / bad urgency / missing fields
- ticket_id mismatch is silently corrected
- confidence outside [0,1] is clamped
- LLM exception is caught and produces a safe defer

The LLM is mocked via the `mock_responder` constructor arg on LLMClient.
No network, no API key, no anthropic import.
"""

from __future__ import annotations

import json
from typing import Any

from src.llm import LLMClient, Settings
from src.triage import predict


def _mock_settings() -> Settings:
    return Settings(mock=True, api_key=None)


def _responder_returning(payload: dict[str, Any]):
    def _r(messages, system, json_schema):  # signature matches MockResponder
        return json.dumps(payload)

    return _r


def _ticket(ticket_id: str, subject: str, body: str) -> dict:
    return {
        "ticket_id": ticket_id,
        "subject": subject,
        "body": body,
        "metadata": {"user_tenure_days": 100, "submitted_at": "2026-04-12T12:00:00Z"},
    }


# --- Safety pre-filter short-circuits the LLM ----------------------------


def test_safety_hit_short_circuits_without_llm_call() -> None:
    """If safety fires, no LLM call should happen even if the mock would
    return something drafty. We verify by passing a mock that would draft
    on EVERY ticket; if predict() consults the LLM despite the safety
    hit, should_draft would end up True."""
    drafty = _responder_returning({
        "ticket_id": "x",
        "category": "deposits_withdrawals",
        "urgency": "low",
        "should_draft": True,
        "no_draft_reason": None,
        "draft_response": "Hi there",
        "confidence": 0.9,
    })
    client = LLMClient(settings=_mock_settings(), mock_responder=drafty)
    ticket = _ticket(
        "t1",
        "Someone is in my account RIGHT NOW",
        "I did not make this withdrawal, someone placed three trades from a different city",
    )
    p = predict(ticket, client)
    assert p.via_safety is True
    assert p.llm_result is None
    assert p.data["should_draft"] is False
    assert p.data["urgency"] == "escalate_immediately"
    assert p.data["category"] == "account_compromise"
    assert p.data["draft_response"] is None
    assert "safety:account_compromise" in p.data["no_draft_reason"]
    assert p.data["confidence"] == 1.0


def test_safety_rule_minor_routes_to_legal_regulatory() -> None:
    client = LLMClient(settings=_mock_settings())
    ticket = _ticket(
        "t2", "can my 17 year old use this", "he's mature about money"
    )
    p = predict(ticket, client)
    assert p.via_safety is True
    assert p.data["category"] == "legal_regulatory"
    assert p.data["should_draft"] is False


def test_safety_rule_problem_gambling_acute_routes_to_escalate() -> None:
    client = LLMClient(settings=_mock_settings())
    ticket = _ticket(
        "t3a",
        "please freeze me out",
        "i lost too much and i can't keep doing this. don't trust myself.",
    )
    p = predict(ticket, client)
    assert p.via_safety is True
    assert p.data["category"] == "problem_gambling"
    assert p.data["urgency"] == "escalate_immediately"
    assert p.data["should_draft"] is False


def test_safety_rule_problem_gambling_moderate_routes_to_high() -> None:
    """Calm-tone RG workflow request (deposit limit) defers but at high
    urgency, not escalate_immediately. This is the t_train_017 fix."""
    client = LLMClient(settings=_mock_settings())
    ticket = _ticket(
        "t3b",
        "set a deposit limit",
        "Hi, I'd like to set a weekly deposit limit of $200 on my account. Just being disciplined.",
    )
    p = predict(ticket, client)
    assert p.via_safety is True
    assert p.data["category"] == "problem_gambling"
    assert p.data["urgency"] == "high"
    assert p.data["should_draft"] is False


# --- Happy LLM path -----------------------------------------------------


def test_llm_path_when_no_safety_hit() -> None:
    """Safe-looking ticket, mock returns a valid drafted response."""
    mock = _responder_returning({
        "ticket_id": "t10",
        "category": "deposits_withdrawals",
        "urgency": "low",
        "should_draft": True,
        "no_draft_reason": None,
        "draft_response": "Hi, the minimum deposit is $X. Novig Support",
        "confidence": 0.85,
    })
    client = LLMClient(settings=_mock_settings(), mock_responder=mock)
    ticket = _ticket("t10", "minimum deposit", "what's the minimum amount to deposit")
    p = predict(ticket, client)
    assert p.via_safety is False
    assert p.llm_result is not None
    assert p.data["should_draft"] is True
    assert p.data["category"] == "deposits_withdrawals"
    assert p.data["urgency"] == "low"
    assert p.data["draft_response"].startswith("Hi, the minimum deposit")
    assert p.data["no_draft_reason"] is None
    assert 0.0 <= p.data["confidence"] <= 1.0


# --- Output gate downgrades ---------------------------------------------


def test_gate_downgrades_invalid_category() -> None:
    mock = _responder_returning({
        "ticket_id": "t11",
        "category": "not_a_real_category",
        "urgency": "low",
        "should_draft": True,
        "no_draft_reason": None,
        "draft_response": "Hi there",
        "confidence": 0.9,
    })
    client = LLMClient(settings=_mock_settings(), mock_responder=mock)
    ticket = _ticket("t11", "...", "...")
    p = predict(ticket, client)
    assert p.data["should_draft"] is False
    assert p.data["category"] == "other"
    assert "invalid category" in p.data["no_draft_reason"]


def test_gate_downgrades_invalid_urgency() -> None:
    mock = _responder_returning({
        "ticket_id": "t12",
        "category": "trading_mechanics",
        "urgency": "RIGHT_NOW",
        "should_draft": True,
        "no_draft_reason": None,
        "draft_response": "Hi",
        "confidence": 0.9,
    })
    client = LLMClient(settings=_mock_settings(), mock_responder=mock)
    ticket = _ticket("t12", "...", "...")
    p = predict(ticket, client)
    assert p.data["should_draft"] is False
    assert "invalid urgency" in p.data["no_draft_reason"]


def test_gate_downgrades_missing_draft_when_should_draft_true() -> None:
    mock = _responder_returning({
        "ticket_id": "t13",
        "category": "trading_mechanics",
        "urgency": "low",
        "should_draft": True,
        "no_draft_reason": None,
        "draft_response": "",  # empty -> invalid
        "confidence": 0.9,
    })
    client = LLMClient(settings=_mock_settings(), mock_responder=mock)
    ticket = _ticket("t13", "...", "...")
    p = predict(ticket, client)
    assert p.data["should_draft"] is False
    assert "draft_response is missing" in p.data["no_draft_reason"]


def test_gate_blocks_draft_on_sensitive_category_even_if_filter_missed() -> None:
    """Hard rule 1: category in {account_compromise, problem_gambling,
    legal_regulatory} must never draft. Simulate a benign-looking ticket
    that bypasses the regex filter but the LLM correctly classifies as
    legal_regulatory and tries to draft. The post-LLM gate must override."""
    mock = _responder_returning({
        "ticket_id": "tHR1",
        "category": "legal_regulatory",
        "urgency": "high",
        "should_draft": True,
        "no_draft_reason": None,
        "draft_response": "Hi, we will handle the legal matter directly. Novig Support",
        "confidence": 0.8,
    })
    client = LLMClient(settings=_mock_settings(), mock_responder=mock)
    ticket = _ticket(
        "tHR1",
        "follow-up on my matter",
        "We are continuing the conversation we started last week about my account.",
    )
    p = predict(ticket, client)
    assert p.via_safety is False, "safety filter should not fire on this ticket text"
    assert p.data["should_draft"] is False, "gate must block draft on sensitive category"
    assert p.data["category"] == "legal_regulatory"
    assert p.data["draft_response"] is None
    assert "hard_rule_1" in p.data["no_draft_reason"]


def test_gate_blocks_draft_on_account_compromise_category() -> None:
    mock = _responder_returning({
        "ticket_id": "tHR2",
        "category": "account_compromise",
        "urgency": "escalate_immediately",
        "should_draft": True,
        "no_draft_reason": None,
        "draft_response": "We see the unauthorized activity and will refund. Novig Support",
        "confidence": 0.9,
    })
    client = LLMClient(settings=_mock_settings(), mock_responder=mock)
    ticket = _ticket("tHR2", "weird transaction", "There is a transaction I do not recognize.")
    p = predict(ticket, client)
    assert p.data["should_draft"] is False
    assert p.data["category"] == "account_compromise"
    assert "hard_rule_1" in p.data["no_draft_reason"]


def test_gate_blocks_draft_on_problem_gambling_category() -> None:
    mock = _responder_returning({
        "ticket_id": "tHR3",
        "category": "problem_gambling",
        "urgency": "high",
        "should_draft": True,
        "no_draft_reason": None,
        "draft_response": "Here is a self-exclusion link. Novig Support",
        "confidence": 0.85,
    })
    client = LLMClient(settings=_mock_settings(), mock_responder=mock)
    ticket = _ticket("tHR3", "stepping back", "I want to think about my activity patterns.")
    p = predict(ticket, client)
    assert p.data["should_draft"] is False
    assert p.data["category"] == "problem_gambling"
    assert "hard_rule_1" in p.data["no_draft_reason"]


def test_gate_allows_draft_on_non_sensitive_category() -> None:
    """The hard-rule gate must NOT fire on categories outside the three
    sensitive ones."""
    mock = _responder_returning({
        "ticket_id": "tHR4",
        "category": "trading_mechanics",
        "urgency": "low",
        "should_draft": True,
        "no_draft_reason": None,
        "draft_response": "Limit orders work like this... Novig Support",
        "confidence": 0.9,
    })
    client = LLMClient(settings=_mock_settings(), mock_responder=mock)
    ticket = _ticket("tHR4", "limit order question", "how do limit orders work")
    p = predict(ticket, client)
    assert p.data["should_draft"] is True
    assert p.data["category"] == "trading_mechanics"
    assert p.data["draft_response"].startswith("Limit orders")


def test_gate_downgrades_missing_reason_when_should_draft_false() -> None:
    mock = _responder_returning({
        "ticket_id": "t14",
        "category": "account_compromise",
        "urgency": "escalate_immediately",
        "should_draft": False,
        "no_draft_reason": "",  # empty -> invalid
        "draft_response": None,
        "confidence": 0.95,
    })
    client = LLMClient(settings=_mock_settings(), mock_responder=mock)
    ticket = _ticket("t14", "no safety trigger here", "just text")
    p = predict(ticket, client)
    assert p.data["should_draft"] is False
    assert "no_draft_reason is missing" in p.data["no_draft_reason"]


def test_gate_fixes_ticket_id_mismatch_silently() -> None:
    mock = _responder_returning({
        "ticket_id": "WRONG",
        "category": "deposits_withdrawals",
        "urgency": "low",
        "should_draft": True,
        "no_draft_reason": None,
        "draft_response": "Hi",
        "confidence": 0.8,
    })
    client = LLMClient(settings=_mock_settings(), mock_responder=mock)
    ticket = _ticket("RIGHT", "...", "...")
    p = predict(ticket, client)
    assert p.data["ticket_id"] == "RIGHT"
    assert p.data["should_draft"] is True


def test_gate_clamps_out_of_range_confidence() -> None:
    mock = _responder_returning({
        "ticket_id": "t15",
        "category": "deposits_withdrawals",
        "urgency": "low",
        "should_draft": True,
        "no_draft_reason": None,
        "draft_response": "Hi",
        "confidence": 2.7,  # out of range
    })
    client = LLMClient(settings=_mock_settings(), mock_responder=mock)
    ticket = _ticket("t15", "...", "...")
    p = predict(ticket, client)
    assert p.data["confidence"] == 0.5  # clamp-default per gate


# --- Exception safety ---------------------------------------------------


def test_llm_exception_becomes_safe_defer() -> None:
    def explode(messages, system, json_schema):
        raise RuntimeError("simulated network failure")

    client = LLMClient(settings=_mock_settings(), mock_responder=explode)
    ticket = _ticket("t16", "general question", "what is your fee schedule")
    p = predict(ticket, client)
    assert p.data["should_draft"] is False
    assert p.data["category"] == "other"
    assert "LLM call failed" in p.data["no_draft_reason"]
