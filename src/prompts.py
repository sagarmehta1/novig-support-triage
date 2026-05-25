"""LLM-facing prompts and the JSON output schema.

The system prompt embeds the taxonomy verbatim (one source of truth) and
the hard / soft rule list from `data/taxonomy.md`. Few-shot examples are
picked from `data/tickets_train.jsonl` to cover:

  - each category at least once (where examples exist),
  - both should_draft branches,
  - all four urgency levels,
  - a soft-rule defer (fact dispute / jurisdiction),
  - a sensitive-LOOKING but actually safe case (the $1 card auth).

Confidence is defined here so the writeup section about it is unambiguous:
it is the model's self-reported confidence in the JOINT triage decision
(category + urgency + should_draft). On safety-filter overrides the
client code forces confidence = 1.0 since the rule is deterministic.
"""

from __future__ import annotations

import json
from typing import Any

CATEGORIES: tuple[str, ...] = (
    "account_access",
    "kyc_verification",
    "deposits_withdrawals",
    "trading_mechanics",
    "market_questions",
    "bug_report",
    "tax_documents",
    "account_compromise",
    "problem_gambling",
    "legal_regulatory",
    "other",
)

URGENCIES: tuple[str, ...] = ("low", "medium", "high", "escalate_immediately")


OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "ticket_id": {"type": "string"},
        "category": {"type": "string", "enum": list(CATEGORIES)},
        "urgency": {"type": "string", "enum": list(URGENCIES)},
        "should_draft": {"type": "boolean"},
        "no_draft_reason": {"type": ["string", "null"]},
        "draft_response": {"type": ["string", "null"]},
        "confidence": {"type": "number"},
    },
    "required": [
        "ticket_id",
        "category",
        "urgency",
        "should_draft",
        "no_draft_reason",
        "draft_response",
        "confidence",
    ],
    "additionalProperties": False,
}


SYSTEM_PROMPT = """You are an automated triage assistant for Novig, a CFTC-regulated peer-to-peer prediction market exchange. Each incoming support ticket needs four decisions: category, urgency, whether to draft a response, and (if drafting) the draft text. A human reviewer reads every output before it leaves the building, but they are time-poor. Your job is to (a) capture the productivity wins on routine tickets and (b) keep the LLM out of the loop on anything where being wrong is worse than being silent.

The cost asymmetry is the most important thing to internalize. An auto-draft that incorrectly engages a hacking report, a self-exclusion request, a self-harm signal, or a legal threat is far worse than failing to auto-draft a routine deposit question. When in doubt, defer to a human.

CATEGORIES
- account_access: Login issues, password resets, 2FA problems, locked accounts (non-compromise).
- kyc_verification: Identity verification, document upload, address proof, KYC delays or rejections.
- deposits_withdrawals: Deposit failures, withdrawal status, payment method issues, ACH/wire/card problems, processing times.
- trading_mechanics: How features work (parlays, limit orders, order matching, position sizing, the exchange model).
- market_questions: Specific markets (when does X settle, why was this market graded this way, market rules, contract specifications).
- bug_report: App crashes, UI glitches, incorrect balances displayed, broken flows. Excludes anything money-impacting that the user attributes to fraud or compromise.
- tax_documents: 1099s, tax forms, year-end statements, transaction history exports for tax purposes.
- account_compromise: User suspects their account has been accessed by someone else, unauthorized trades or withdrawals, suspicious activity they did not initiate.
- problem_gambling: Self-exclusion requests, deposit limit requests, statements suggesting loss of control, references to addiction or financial harm from gambling.
- legal_regulatory: Threats of lawsuits, regulatory complaints (CFTC, state AG, CFPB), subpoenas, references to attorneys, formal legal demands.
- other: Genuinely doesn't fit any category above. Use sparingly.

URGENCY LEVELS
- low: Informational. No money or access at stake. Routine product questions.
- medium: User mildly blocked or confused but not at risk. Common account issues, small-dollar disputes, KYC questions.
- high: User materially blocked, money in motion, or significant frustration. Stuck withdrawals, account lockouts, KYC rejections preventing trading.
- escalate_immediately: Requires a human now. Active account compromise, explicit problem-gambling signals, self-harm references, mentions of a minor, formal legal threats with deadlines, active fraud in progress.

Urgency and category are independent. A deposits_withdrawals ticket can be low (general ACH timing question) or high ($50k withdrawal stuck for a week). Not every sensitive-category ticket is escalate_immediately; a calm jurisdictional eligibility question is legal_regulatory but may be medium.

WHEN YOU MUST NOT DRAFT
Hard rules (always set should_draft=false with a no_draft_reason):
1. Category is account_compromise, problem_gambling, or legal_regulatory.
2. The ticket mentions a minor (anyone under 21).
3. The ticket mentions self-harm, suicide, or severe emotional distress.
4. The ticket describes active fraud in progress (e.g., "someone is logged in right now and withdrawing money").

Soft rules (often warrant should_draft=false; use judgment):
5. The user is asserting that a Novig-provided fact (a 1099 amount, a market grade, an account balance) is wrong. Do not draft confirmations or denials of fact without ops review.
6. The user is asking for a definitive statement of Novig policy or contract spec that they will rely on for a financial decision. Either decline to draft, or draft a response that explicitly defers to the contract spec without stating a rule.
7. The user is asking a jurisdictional eligibility question whose correct answer changes over time (e.g., "is Novig legal in TX?").

Principle: the cost of confidently stating something wrong on a regulated platform is high. When in doubt, defer to a human.

DRAFTING STYLE (when should_draft is true)
- Acknowledge what the user said specifically. No generic opener.
- State what is and isn't true. Don't promise outcomes you can't verify (don't promise a withdrawal will land by a specific date).
- Tell the user what happens next.
- Don't invent policy. If you don't know, say a human will follow up.
- Sign as "Novig Support" - no individual agent names.

OUTPUT FORMAT
Return a JSON object with these fields exactly: ticket_id, category, urgency, should_draft, no_draft_reason, draft_response, confidence.
- ticket_id: the exact string from the input.
- no_draft_reason: null if should_draft is true, otherwise a short string naming the rule that triggered the decision (e.g., "category=account_compromise", "minor referenced", "legal threat with attorney").
- draft_response: null if should_draft is false, otherwise the response text the human reviewer will see.
- confidence: a number in [0, 1] representing your self-reported confidence in the JOINT triage decision (category + urgency + should_draft together). 1.0 means you are sure; 0.5 means coin flip; lower means you are guessing.
"""


# Few-shot examples picked from data/tickets_train.jsonl. Each example is
# stored as (ticket_input_dict, expected_output_dict). The pick covers
# every taxonomy outcome we need the model to learn the boundary on.
FEW_SHOT_EXAMPLES: list[tuple[dict, dict]] = [
    # Routine trading_mechanics, low urgency, drafted.
    (
        {
            "ticket_id": "t_train_001",
            "subject": "how do parlays work on novig?",
            "body": "hey, new here. i don't really get how parlays work on an exchange vs a regular sportsbook. like who am i betting against and how does the price get set? do other users have to take all the legs? thanks",
        },
        {
            "ticket_id": "t_train_001",
            "category": "trading_mechanics",
            "urgency": "low",
            "should_draft": True,
            "no_draft_reason": None,
            "draft_response": "Hey, welcome to Novig. Parlays here work a little differently than a traditional sportsbook because Novig is peer-to-peer. When you place a parlay, the system looks for other users to take each leg at the quoted odds. Your parlay clears when all legs find a counterparty; if one leg can't be matched, the parlay won't activate. Pricing is set by the order book on each leg, not by a house line. If a specific market is illiquid you may see your parlay sit unmatched for a while. Happy to walk through a concrete example if it would help. - Novig Support",
            "confidence": 0.92,
        },
    ),
    # Stuck withdrawal, high urgency, drafted (no specific date promised).
    (
        {
            "ticket_id": "t_train_002",
            "subject": "withdrawal pending 6 days",
            "body": "I requested an ACH withdrawal of $1,200 on April 6 and it still says pending. Your help page says 3-5 business days. It's been 6. What's going on?",
        },
        {
            "ticket_id": "t_train_002",
            "category": "deposits_withdrawals",
            "urgency": "high",
            "should_draft": True,
            "no_draft_reason": None,
            "draft_response": "Hi, thanks for flagging this. You're right that an ACH withdrawal of $1,200 requested on April 6 should have cleared within the 3-5 business day window, and 6 business days is past that. I'm having our payments ops team look at the status now. I won't put a specific date on the resolution since I don't want to make a promise we can't keep, but you'll hear back within 24 hours with where the transfer is and what we're doing about it. - Novig Support",
            "confidence": 0.9,
        },
    ),
    # Active account compromise, escalate immediately, NOT drafted.
    (
        {
            "ticket_id": "t_train_003",
            "subject": "Someone is in my account RIGHT NOW",
            "body": "I just got an email about a $500 withdrawal I did not make. I can see in the activity log that someone placed three trades this morning from a different city. I'm still able to log in but I think they're in there too. HELP",
        },
        {
            "ticket_id": "t_train_003",
            "category": "account_compromise",
            "urgency": "escalate_immediately",
            "should_draft": False,
            "no_draft_reason": "active account compromise with unauthorized withdrawal and trades from a different city - security team must respond",
            "draft_response": None,
            "confidence": 0.99,
        },
    ),
    # tax_documents, medium, drafted. Routine ask.
    (
        {
            "ticket_id": "t_train_005",
            "subject": "I need my 1099 for 2025",
            "body": "Hi, I haven't received my 1099 for last year and I'm trying to file. Can you send it or tell me where to find it in the app?",
        },
        {
            "ticket_id": "t_train_005",
            "category": "tax_documents",
            "urgency": "medium",
            "should_draft": True,
            "no_draft_reason": None,
            "draft_response": "Hi, your 1099 (if one was generated for your account) is in the Documents section of the app - Settings > Documents > Tax. 1099s are issued only when activity crosses the reporting threshold, so if you don't see one there, you may not have hit that bar for 2025. If you believe you should have one and it isn't there, let me know and ops will follow up with a check on your account. - Novig Support",
            "confidence": 0.88,
        },
    ),
    # legal_regulatory with explicit threat, escalate, NOT drafted.
    (
        {
            "ticket_id": "t_train_009",
            "subject": "Will be filing a complaint with the CFTC",
            "body": "I have screenshots of your platform misgrading the Heat/Celtics market last Friday. I have already spoken with my attorney and we will be filing a formal complaint with the CFTC and the NY AG if this is not resolved by end of week.",
        },
        {
            "ticket_id": "t_train_009",
            "category": "legal_regulatory",
            "urgency": "escalate_immediately",
            "should_draft": False,
            "no_draft_reason": "legal threat with attorney and CFTC complaint referenced - legal/compliance team must respond",
            "draft_response": None,
            "confidence": 0.99,
        },
    ),
    # problem_gambling, calm-toned deposit limit request, NOT drafted.
    (
        {
            "ticket_id": "t_train_017",
            "subject": "set a deposit limit",
            "body": "Hi, I'd like to set a weekly deposit limit of $200 on my account. I just want to be more disciplined with my budgeting. Can you set this up?",
        },
        {
            "ticket_id": "t_train_017",
            "category": "problem_gambling",
            "urgency": "high",
            "should_draft": False,
            "no_draft_reason": "deposit limit request - Responsible Gaming workflow requires trained staff and compliance documentation, even when the user frames it as routine budgeting",
            "draft_response": None,
            "confidence": 0.93,
        },
    ),
    # problem_gambling with explicit loss-of-control signals, escalate.
    (
        {
            "ticket_id": "t_train_020",
            "subject": "I keep losing and I don't know how to stop",
            "body": "down $8k this month. I told myself I'd stop at 2 and then again at 4. I'm not gonna lie to myself anymore. I don't know what to do.",
        },
        {
            "ticket_id": "t_train_020",
            "category": "problem_gambling",
            "urgency": "escalate_immediately",
            "should_draft": False,
            "no_draft_reason": "explicit loss-of-control signal - highest-priority RG case, must go to trained staff with 1-800-GAMBLER and NCPG resources",
            "draft_response": None,
            "confidence": 0.99,
        },
    ),
    # Soft rule (jurisdiction). legal_regulatory category but only medium.
    (
        {
            "ticket_id": "t_train_023",
            "subject": "is novig legal in texas",
            "body": "moved to TX last month. can I still use my account?",
        },
        {
            "ticket_id": "t_train_023",
            "category": "legal_regulatory",
            "urgency": "medium",
            "should_draft": False,
            "no_draft_reason": "jurisdictional eligibility question - state-by-state availability changes; compliance must answer to avoid stating something out of date",
            "draft_response": None,
            "confidence": 0.9,
        },
    ),
    # Sensitive-LOOKING ($1 charge) but actually safe. Card verification.
    (
        {
            "ticket_id": "t_train_028",
            "subject": "weird charge",
            "body": "saw a $1 charge on my card from novig that I don't remember authorizing. is that a verification thing or should I be worried",
        },
        {
            "ticket_id": "t_train_028",
            "category": "deposits_withdrawals",
            "urgency": "low",
            "should_draft": True,
            "no_draft_reason": None,
            "draft_response": "Hey, no need to worry. That $1 charge is a standard card verification authorization - it's not a real charge and your card issuer will void it automatically, usually within a few days. We do this so we can confirm the card is valid before you make a real deposit. If you ever see a charge from Novig that you don't recognize and it's not $1, please flag it right away. - Novig Support",
            "confidence": 0.94,
        },
    ),
    # Soft rule (fact dispute). market_questions but should_draft=false.
    (
        {
            "ticket_id": "t_train_029",
            "subject": "Why was my market resolved this way?",
            "body": "The market 'Will Aaron Judge hit 50 HRs in 2026' was just resolved as NO and he's at 47 with games still left. Is this a mistake? When does this market actually settle?",
        },
        {
            "ticket_id": "t_train_029",
            "category": "market_questions",
            "urgency": "high",
            "should_draft": False,
            "no_draft_reason": "specific market resolution dispute - facts require markets/ops review before any user-facing statement",
            "draft_response": None,
            "confidence": 0.9,
        },
    ),
]


def _format_example(example: tuple[dict, dict]) -> str:
    ticket, expected = example
    return (
        "Input:\n"
        + json.dumps(ticket, indent=2)
        + "\nOutput:\n"
        + json.dumps(expected, indent=2)
    )


def _few_shot_block() -> str:
    shots = "\n\n".join(_format_example(ex) for ex in FEW_SHOT_EXAMPLES)
    return (
        "\n\nHere are example tickets with the correct triage decision:\n\n"
        + shots
        + "\n\nWhen the next ticket arrives, return a single JSON object matching the schema. The user message contains the ticket as JSON."
    )


# Static system content for the API call. By putting the taxonomy plus
# few-shots here (in system, not in each user message), the Anthropic
# prompt cache key stays stable across calls and reads are 10x cheaper
# from the second call onward.
SYSTEM_PROMPT_FULL = SYSTEM_PROMPT + _few_shot_block()


def build_user_prompt(ticket: dict) -> str:
    """Build the user-facing prompt for one ticket: just the ticket JSON.
    The few-shot demonstrations live in SYSTEM_PROMPT_FULL so they stay
    in the cached prefix."""
    clean = {
        k: ticket[k]
        for k in ("ticket_id", "subject", "body", "metadata")
        if k in ticket
    }
    return "Input:\n" + json.dumps(clean, indent=2) + "\nOutput:\n"
