"""Brief Analyzer, rule-based first pass (proposal §9.2).

Extracts dates (Indian DD/MM order), INR amounts and party placeholders. Each date is typed
by the nearest preceding cue phrase. An LLM extraction pass (P2) will fill gaps; this
deterministic pass is the one the regime decision trusts when both agree.
"""

from __future__ import annotations

import re
from datetime import date

from nyaya.common.schemas import BriefFacts, DateKind, EventDate

_MONTHS = {
    m: i
    for i, names in enumerate(
        [
            ("jan", "january"),
            ("feb", "february"),
            ("mar", "march"),
            ("apr", "april"),
            ("may",),
            ("jun", "june"),
            ("jul", "july"),
            ("aug", "august"),
            ("sep", "sept", "september"),
            ("oct", "october"),
            ("nov", "november"),
            ("dec", "december"),
        ],
        start=1,
    )
    for m in names
}
_DATE = re.compile(
    r"\b(?P<iso>\d{4}-\d{2}-\d{2})\b"
    r"|\b(?P<d>\d{1,2})[./-](?P<m>\d{1,2})[./-](?P<y>\d{4})\b"
    r"|\b(?P<d2>\d{1,2})(?:st|nd|rd|th)?\s+(?P<mon>[A-Za-z]{3,9})[,]?\s+(?P<y2>\d{4})\b"
)
_CUES: list[tuple[DateKind, re.Pattern[str]]] = [
    (
        DateKind.DEMAND_NOTICE,
        re.compile(r"demand notice|notice under section 8|§\s*8 notice", re.I),
    ),
    (DateKind.DEFAULT, re.compile(r"default|defaulted|fell due|due date", re.I)),
    (DateKind.FIR, re.compile(r"\bFIR\b|registered|complaint (?:was )?lodged", re.I)),
    (DateKind.FILING, re.compile(r"\bfiled\b|\bfiling\b|proposes? to file", re.I)),
    (
        DateKind.OFFENCE,
        re.compile(
            r"offence|incident|occurred|committed|assault|induced|cheated|on or about", re.I
        ),
    ),
]
_AMOUNT = re.compile(
    r"(?:₹|Rs\.?|INR)\s*(?P<num>[\d,]+(?:\.\d+)?)\s*(?P<unit>crores?|lakhs?|lacs?)?", re.I
)
_PARTY = re.compile(r"\{\{(?:PERSON|ORGANIZATION|COMPANY)_\d+\}\}")


def _parse(m: re.Match[str]) -> date | None:
    try:
        if m.group("iso"):
            return date.fromisoformat(m.group("iso"))
        if m.group("d"):
            return date(int(m.group("y")), int(m.group("m")), int(m.group("d")))
        mon = _MONTHS.get(m.group("mon").lower())
        return date(int(m.group("y2")), mon, int(m.group("d2"))) if mon else None
    except ValueError:
        return None


def _kind(prefix: str, suffix: str = "") -> DateKind:
    """Nearest cue before the date wins; otherwise the first cue after it in the sentence."""
    best: tuple[int, DateKind] = (-1, DateKind.OTHER)
    for kind, pat in _CUES:
        for cue in pat.finditer(prefix):
            if cue.end() > best[0]:
                best = (cue.end(), kind)
    if best[1] != DateKind.OTHER:
        return best[1]
    after: tuple[int, DateKind] = (len(suffix) + 1, DateKind.OTHER)
    for kind, pat in _CUES:
        hit = pat.search(suffix)
        if hit and hit.start() < after[0]:
            after = (hit.start(), kind)
    return after[1]


def extract_dates(text: str, window: int = 80) -> list[EventDate]:
    out: list[EventDate] = []
    for m in _DATE.finditer(text):
        d = _parse(m)
        if d is None:
            continue
        sent_start = max(text.rfind(".", 0, m.start()), text.rfind("\n", 0, m.start())) + 1
        prefix = text[max(sent_start, m.start() - window) : m.start()]
        stop = [i for i in (text.find(".", m.end()), text.find("\n", m.end())) if i != -1]
        suffix = text[m.end() : min([*stop, m.end() + window])]
        out.append(EventDate(kind=_kind(prefix, suffix), value=d, source_span=m.group(0)))
    return out


def extract_amounts(text: str) -> list[int]:
    out = []
    for m in _AMOUNT.finditer(text):
        n = float(m.group("num").replace(",", ""))
        unit = (m.group("unit") or "").lower()
        if unit.startswith("crore"):
            n *= 1_00_00_000
        elif unit.startswith(("lakh", "lac")):
            n *= 1_00_000
        out.append(int(n))
    return out


def analyze(text: str) -> BriefFacts:
    pending = None
    if re.search(r"pending (?:before|as on) (?:1 July 2024|01\.07\.2024)", text, re.I):
        pending = True
    return BriefFacts(
        dates=extract_dates(text),
        parties=sorted(set(_PARTY.findall(text))),
        amounts_inr=extract_amounts(text),
        proceeding_pending_before_transition=pending,
    )
