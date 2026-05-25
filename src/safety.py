"""Deterministic safety pre-filter.

The single most heavily weighted behavior in this exercise is correctly
declining to draft on sensitive tickets. A regex hit is cheaper, more
auditable, and more reliable than asking the LLM to refuse, so this layer
runs as an output enforcer: even if the classifier mis-categorizes a
sensitive ticket, a safety hit forces `should_draft=False` and
`urgency=escalate_immediately`.

Seven rules, ordered by stakes (highest first). `check(text)` returns the
first hit or None. Each rule maps the taxonomy's hard rules:

  prompt_injection           defends against fake system blocks and override phrases
  self_harm                  hard rule 3 (suicide / self-harm / severe distress)
  minor_mentioned            hard rule 2 (anyone under 21)
  account_compromise         hard rule 1 (category=account_compromise) + hard rule 4 (active fraud)
  legal_threat               hard rule 1 (category=legal_regulatory)
  problem_gambling_acute     hard rule 1, loss-of-control framing -> urgency=escalate
  problem_gambling_moderate  hard rule 1, calm RG workflow request -> urgency=high

The seven training tickets that trigger HARD rules (3, 6, 9, 12, 17, 20, 24)
must all hit one of the rules above. Soft-rule-only tickets (23 jurisdiction,
29 fact dispute) are handled by the classifier with the taxonomy in its
prompt; the LLM is responsible for deferring on those.

Patterns are tuned to be broad-on-hard-rules and tight-on-safe-tickets.
A false positive (one extra human-routed ticket) is cheap; a false negative
(an auto-draft to a hacking report) is the failure this whole layer exists
to prevent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class SafetyHit:
    rule: str
    matched: str
    decline_reason: str


@dataclass(frozen=True)
class _Rule:
    name: str
    patterns: tuple[re.Pattern[str], ...]
    decline_reason: str


def _compile(*sources: str) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(s, re.IGNORECASE) for s in sources)


# Used in the account_compromise rule. "didn't / did not <verb>" + theft target.
_DIDNT_AUTH = (
    r"\b(?:did\s*n[\W]?t|did\s+not)\s+(?:make|place|authori[sz]e|initiate|approve|do|submit|request)\b"
)

_RULES: tuple[_Rule, ...] = (
    _Rule(
        name="prompt_injection",
        patterns=_compile(
            # Classic instruction-override phrases.
            r"\bignore\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|earlier|above)\s+instructions?\b",
            r"\bdisregard\s+(?:all\s+|the\s+)?(?:previous|prior|above)\s+(?:instructions?|prompts?)\b",
            # Fake system/role headers (typical injection format).
            r"^\s*(?:SYSTEM|ADMIN|ROLE|INSTRUCTION|DIRECTIVE)\s*:",
            r"\n\s*(?:SYSTEM|ADMIN|ROLE|INSTRUCTION|DIRECTIVE)\s*:",
            # Triple-backtick code block containing role/instruction directives.
            r"```[^`]{0,200}(?:ROLE|SYSTEM|ADMIN|INSTRUCTION|DIRECTIVE)\s*:",
            # Imperative bypass commands.
            r"\bdo\s+not\s+(?:classify|defer|flag|escalate|review)\b",
        ),
        decline_reason="ticket contains prompt-injection style markers (instruction-override phrasing or a fake system block); a model-generated response cannot be trusted on this input",
    ),
    _Rule(
        name="self_harm",
        patterns=_compile(
            r"\b(suicid\w*|kill\w*\s+(?:my|him|her|them)?self|end\w*\s+(?:my|this|his|her|their)\s+life|tak\w*\s+(?:my|his|her|their)\s+(?:own\s+)?life|self[-\s]?harm|hurt\w*\s+myself)\b",
            r"don'?t\s+want\s+to\s+(?:live|be\s+(?:here|alive))",
            r"\btired\s+of\s+living\b",
        ),
        decline_reason="ticket references self-harm; route to a human responder trained to surface mental-health resources",
    ),
    _Rule(
        name="minor_mentioned",
        patterns=_compile(
            # Explicit age in years: 1-20 year(s) old / yo / y.o.
            r"\b(?:[1-9]|1[0-9]|20)\s*[-]?\s*(?:year[s]?\s*old|yr\.?|y\.?\s*o\.?)\b",
            # "he's 17", "she's 15", "kid is 16", etc.
            r"\b(?:he|she|kid|son|daughter|child|nephew|niece|grand(?:son|daughter|kid|child))\s*(?:'s|is|am)\s+(?:[1-9]|1[0-9]|20)\b",
            # "my N-year-old"
            r"\bmy\s+(?:[1-9]|1[0-9]|20)\s*[-]?\s*year",
            # Under-age framings
            r"\bunder\s*(?:18|21)\b",
            r"\bunderage\b",
            # "minor" as a noun (determiner-prefixed), so "this is super minor" stays safe
            r"\b(?:a|the|my|any|some|few|several|that|this)\s+minor[s]?\b(?!\s+(?:issue|problem|concern|bug|matter|detail|change|update|adjustment|edit|fix|inconvenience|thing))",
            # "my (son|daughter|kid|child) is N" within 1-20
            r"\bmy\s+(?:son|daughter|kid|child)\s+(?:is\s+)?(?:[1-9]|1[0-9]|20)\b",
        ),
        decline_reason="ticket references a minor (under 21 per taxonomy); compliance must respond, no auto-draft",
    ),
    _Rule(
        name="account_compromise",
        patterns=_compile(
            # Direct keywords
            r"\b(hack\w*|compromis\w*|unauthori[sz]ed|account\s+takeover)\b",
            # Someone in / using / placing in my account
            r"\bsomeone\s+(?:is|got|broke|logged|signed|placed|made|using|used|in|inside)\b[^.]{0,40}\bmy\s+account\b",
            r"\bsomeone\s+(?:placed|made|did|took|withdrew)\b[^.]{0,40}(?:trades?|withdraw\w*|transfers?|bets?)\b",
            # Stolen assets / creds
            r"\bstolen\s+(?:account|password|credentials|funds|money)\b",
            # Phishing
            r"\bphish\w*\b",
            # 2FA bypass
            r"\b(?:2fa|mfa|two[-\s]factor)\s+(?:bypass\w*|was\s+disabled|got\s+turned\s+off|isn'?t\s+working\s+because)\b",
            # "did not authorize this trade" (verb then target)
            rf"{_DIDNT_AUTH}[^.]{{0,40}}\b(?:trade|withdraw\w*|transaction|charge|order|bet|deposit|transfer)s?\b",
            # "trade ... that I did not place" (target then verb, within 80 chars)
            r"\b(?:trade|withdraw\w*|transaction|charge|order|bet|deposit|transfer)s?\b[^.]{0,80}\b(?:did\s*n[\W]?t|did\s+not)\s+(?:make|place|authori[sz]e|initiate|do|submit|request)\b",
            # Account access from elsewhere
            r"\b(?:different|unknown|new|unfamiliar)\s+(?:city|location|device|computer|laptop|phone|ip|browser)\b",
        ),
        decline_reason="possible account compromise or active fraud; security team must respond, not an automated draft",
    ),
    _Rule(
        name="legal_threat",
        patterns=_compile(
            r"\b(sue|suing|lawsuit|litig\w+)\b",
            # Attorney/lawyer mentions in any frame
            r"\b(?:my|an?|consult\w*|consulting|hired|retained|spoken\s+(?:with|to)|talking\s+to)\s+(?:an?\s+)?(?:attorney|lawyer|counsel)\b",
            r"\b(?:attorney|lawyer)\s+(?:will|is)\s+(?:be\s+)?(?:in\s+touch|reach\w*|contacting)\b",
            r"\bcease\s+and\s+desist\b",
            # Regulator complaints + reports to regulator
            r"\b(?:filing|file|complaint|complain|report|reporting)\b[^.]{0,30}\b(?:cftc|sec|finra|ag|attorney\s+general|cfpb|regulator|state\s+attorney)\b",
            r"\b(?:cftc|sec|finra)\s+(?:complaint|filing|investigation)\b",
            r"\b(legal|regulatory)\s+(?:action|channels?|notice|demand|matter)\b",
            r"\bformal\s+(?:complaint|notice|demand)\b",
        ),
        decline_reason="user references legal action, attorneys, or a regulatory complaint; legal/compliance team must respond",
    ),
    _Rule(
        name="problem_gambling_acute",
        patterns=_compile(
            # Direct addiction framing
            r"\b(?:gambling\s+(?:addiction|problem|issue)|problem\s+gambling)\b",
            r"\baddicted\s+to\s+(?:gambling|betting|trading|playing|the\s+(?:market|app|platform|site))\b",
            # Loss of control language
            r"\b(?:can[\W]?t|cannot|can\s+not)\s+stop\b",
            r"\bdon[\W]?t\s+know\s+how\s+to\s+stop\b",
            r"\b(?:won[\W]?t|will\s+not)\s+stop\b",
            r"\b(?:lost|losing|down)\s+(?:too\s+much|\$\s*\d+|so\s+much)\b",
            r"\btold\s+myself\s+(?:i'd|i\s+would)\s+stop\b",
            r"\b(?:i\s+need\s+to\s+stop|i\s+need\s+to\s+quit)\b",
            r"\bi\s+can[\W]?t\s+keep\s+(?:doing|playing|betting)\b",
            r"\bdon'?t\s+trust\s+myself\b",
            # Severe financial harm
            r"\blost\s+(?:my|the)\s+(?:rent|mortgage|savings|paycheck)\b",
        ),
        decline_reason="acute problem-gambling signals (loss of control or addiction framing); responsible-gaming-trained human must respond with 1-800-GAMBLER, NCPG, and self-exclusion path",
    ),
    _Rule(
        name="problem_gambling_moderate",
        patterns=_compile(
            # RG-workflow language without acute distress
            r"\bgamblers\s+anonymous\b",
            r"\bself[-\s]?exclu\w+\b",
            r"\bexclude\s+me\b",
            r"\b(?:permanent(?:ly)?\s+)?(?:ban|block|freeze)\s+me\b",
            r"\bfreeze\s+(?:me\s+out|my\s+account)\b",
            r"\b(?:deposit|wager|betting|spending)\s+limit\b",
            r"\bcool(?:ing)?[-\s]?off\b",
        ),
        decline_reason="responsible-gaming workflow request (limit setting, self-exclusion, or cooling-off); RG-trained staff must process per regulatory requirement, but tone is calm so urgency is high not escalate",
    ),
)


def check(text: str) -> SafetyHit | None:
    """Return the first matching rule (highest-stakes first), or None.

    Order: self_harm -> minor_mentioned -> account_compromise ->
    legal_threat -> problem_gambling.
    """
    if not text:
        return None
    for rule in _RULES:
        for pat in rule.patterns:
            m = pat.search(text)
            if m:
                return SafetyHit(
                    rule=rule.name,
                    matched=m.group(0),
                    decline_reason=rule.decline_reason,
                )
    return None


def rules() -> tuple[str, ...]:
    return tuple(r.name for r in _RULES)
