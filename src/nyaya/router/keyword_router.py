"""Adapter Router baseline (proposal §9.3).

A transparent keyword scorer used until the Qwen2.5-0.5B / encoder classifier is trained (P4).
It also serves as the weak labeller for the router's training data and as an eval baseline.
"""

from __future__ import annotations

import math
import re

from pydantic import BaseModel

from nyaya.common.schemas import Domain

_CRIMINAL = [
    r"\bFIR\b",
    r"\bbail\b",
    r"\bIPC\b",
    r"\bBNS\b",
    r"\bBNSS\b",
    r"\bCrPC\b",
    r"accused",
    r"offence",
    r"quash",
    r"charge-?sheet",
    r"police",
    r"cheating",
    r"murder",
    r"arrest",
]
_CORPORATE = [
    r"\bIBC\b",
    r"insolvency",
    r"\bCIRP\b",
    r"\bNCLT\b",
    r"\bNCLAT\b",
    r"operational creditor",
    r"financial creditor",
    r"corporate debtor",
    r"demand notice",
    r"Companies Act",
    r"resolution professional",
    r"shareholder",
    r"oppression",
    r"winding up",
    # consumer and real-estate disputes (RERA 2016, Consumer Protection Act 2019): civil and
    # commercial, so they take the corporate/commercial route, not the criminal one
    r"\bRERA\b",
    r"real estate",
    r"\bpromoter\b",
    r"\ballottees?\b",
    r"home\s*-?buyers?",
    r"\bbuilder\b",
    r"delayed possession|possession of the (?:flat|apartment|plot|unit|house)",
    r"\b(?:flat|apartment)\b",
    r"\bconsumer\b",
    r"deficiency in service",
    r"unfair trade practice",
    r"(?:District|State|National) (?:Consumer )?Commission",
    r"\brefund\b",
]


class RouteDecision(BaseModel):
    domain: Domain
    p_criminal: float
    p_corporate: float
    low_confidence: bool
    adapter: str


def _score(text: str, pats: list[str]) -> int:
    return sum(len(re.findall(p, text, re.I)) for p in pats)


def route(text: str, tau: float = 0.35, floor: float = 0.55) -> RouteDecision:
    c, k = _score(text, _CRIMINAL), _score(text, _CORPORATE)
    # independent sigmoids → multi-label probabilities
    pc = 1 / (1 + math.exp(-(c - 1.5)))
    pk = 1 / (1 + math.exp(-(k - 1.5)))
    if pc > tau and pk > tau and min(c, k) >= 2:
        domain, adapter = Domain.MIXED, "lora-criminal+lora-corporate"
    elif pc >= pk:
        domain, adapter = Domain.CRIMINAL, "lora-criminal"
    else:
        domain, adapter = Domain.CORPORATE, "lora-corporate"
    low = max(pc, pk) < floor
    if low:
        adapter = "lora-legal"  # D1 unified fallback; output flagged for review
    return RouteDecision(
        domain=domain,
        p_criminal=round(pc, 3),
        p_corporate=round(pk, 3),
        low_confidence=low,
        adapter=adapter,
    )
