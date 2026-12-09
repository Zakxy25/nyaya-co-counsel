"""Grounding checks (proposal §9.7/§9.8, hard gates) that the citation verifier cannot see.

The citation verifier checks what an answer *does* cite. These checks catch answers that pass
it by citing nothing, by stating facts no source gives, or by applying the wrong law:

1. `check_sources_cited`: RULE or APPLICATION must cite at least one retrieved statute [S#]
   when statutes were retrieved. An answer that names sections from memory is ungrounded.
2. `check_figures`: every time limit ("within 30 days", "seven years") and money amount
   ("₹40 lakh") must appear in the brief, the regime block, or a passage cited in the same
   sentence. A deadline nobody gave the model is invented.
3. `check_old_law_applied`: where the regime decision says an old Act governs (an offence
   before 1 July 2024 → IPC), APPLICATION, CONCLUSION and ACTION ITEMS must not apply the new
   section on its own. "Section 318(4) BNS" alone fails; "Section 420 IPC (now Section 318(4)
   BNS)" passes.
"""

from __future__ import annotations

import re

from nyaya.common.schemas import ContextBundle
from nyaya.transition.engine import Regime, RegimeDecision
from nyaya.verify.acts import names
from nyaya.verify.citations import ID_REF
from nyaya.verify.irac import _split

# ---------------------------------------------------------------- 1. sources cited


def check_sources_cited(text: str, ctx: ContextBundle) -> list[str]:
    statutes = {p.ref_id for p in ctx.passages if p.ref_id.startswith("S")}
    if not statutes:
        return []
    parts = _split(text)
    body = parts.get("RULE", "") + "\n" + parts.get("APPLICATION", "")
    if any(m.group(1) in statutes for m in ID_REF.finditer(body)):
        return []
    return [
        "RULE and APPLICATION cite no retrieved statute: support the rule with at least one "
        "[S#] from the context"
    ]


# ---------------------------------------------------------------- 2. figures
_WORD_NUM = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30, "forty-five": 45,
    "sixty": 60, "ninety": 90, "hundred": 100, "one hundred and eighty": 180,
}  # fmt: skip
_NUM_WORDS = "|".join(sorted((re.escape(w) for w in _WORD_NUM), key=len, reverse=True))
DURATION = re.compile(
    rf"\b(?P<n>\d{{1,4}}|{_NUM_WORDS})(?:\s*\(\d+\))?[\s-]*(?P<unit>day|week|month|year)s?\b",
    re.I,
)
MONEY = re.compile(
    r"(?:₹|\bRs\.?|\bINR)\s*(?P<amt>\d[\d,]*(?:\.\d+)?)\s*(?P<scale>lakhs?|crores?|lacs?)?",
    re.I,
)


def _duration_key(m: re.Match[str]) -> str:
    n = m.group("n").lower()
    value = int(n) if n.isdigit() else _WORD_NUM[n]
    return f"{value} {m.group('unit').lower()}"


def _money_key(m: re.Match[str]) -> str:
    amt = float(m.group("amt").replace(",", ""))
    scale = (m.group("scale") or "").lower()
    if scale.startswith(("lakh", "lac")):
        amt *= 100_000
    elif scale.startswith("crore"):
        amt *= 10_000_000
    return f"₹{amt:.0f}"


def figures(text: str) -> dict[str, str]:
    """Normalised key → the span as written, for every duration and money amount."""
    out = {_duration_key(m): m.group(0) for m in DURATION.finditer(text)}
    out |= {_money_key(m): m.group(0) for m in MONEY.finditer(text)}
    return out


def _segments(text: str) -> list[str]:
    """Sentences and bullet lines: the unit within which a figure must be cited."""
    return [s for s in re.split(r"(?<=[.;])\s+|\n+", text) if s.strip()]


def check_figures(text: str, ctx: ContextBundle, brief: str, regime_block: str = "") -> list[str]:
    known = set(figures(brief)) | set(figures(regime_block))
    refs = ctx.by_ref()
    errs: list[str] = []
    for seg in _segments(text):
        cited = {
            k
            for m in ID_REF.finditer(seg)
            if m.group(1) in refs
            for k in figures(refs[m.group(1)].text)
        }
        for key, span in figures(seg).items():
            if key not in known and key not in cited:
                msg = (
                    f"{span.strip()!r} is not in the brief or in a passage cited in the same "
                    "sentence: cite the source or remove it"
                )
                if msg not in errs:
                    errs.append(msg)
    return errs


# ---------------------------------------------------------------- 3. old law applied
_PAIRS = {"substantive": ("IPC", "BNS"), "procedure": ("CrPC", "BNSS"), "evidence": ("IEA", "BSA")}


def check_old_law_applied(text: str, decision: RegimeDecision) -> list[str]:
    parts = _split(text)
    body = "\n".join(parts.get(h, "") for h in ("APPLICATION", "CONCLUSION", "ACTION ITEMS"))
    errs: list[str] = []
    for kind, (old, new) in _PAIRS.items():
        if getattr(decision, kind) != Regime.OLD:
            continue
        for seg in _segments(body):
            if names(new).search(seg) and not names(old).search(seg):
                errs.append(
                    f"the {old} governs this matter, but {seg.strip()[:80]!r} applies {new} on "
                    f"its own: give the {old} section, e.g. 'Section 420 IPC (now Section 318(4) "
                    "BNS)'"
                )
                break
    return errs
