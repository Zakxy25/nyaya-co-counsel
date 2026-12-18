"""Indian PII recognizers (proposal §9.1).

Two kinds, both standalone (no Presidio or NER model, so the gateway runs anywhere):

* Identifier patterns (`RECOGNIZERS`): Aadhaar, PAN, GSTIN, phone, email … Checksums cut false
  positives: Aadhaar uses Verhoeff, GSTIN uses its mod-36 check character.
* Contextual finders (`find_names`, `find_organisations`, `find_addresses`) for the way Indian
  briefs and FIRs introduce people and places: honorifics (Mr., Smt., Shri), relations (S/o,
  D/o, W/o), party roles ("the accused Ramesh Kumar", "one Suresh"), "M/s … Pvt. Ltd.", and
  "R/o …" / "House No. …" addresses up to the PIN code. A name found once is also masked where
  it appears again, in full or by first name or surname, under the same token.

These are rules, not a trained model: a name with no cue ("Ramesh went home") is missed, so
the UI still asks users to anonymise briefs, and the gateway is defence in depth.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass

# ---------------------------------------------------------------- checksums
_V_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
    [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2],
    [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_V_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
    [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
    [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]


def verhoeff_valid(number: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(number)):
        c = _V_D[c][_V_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_check_digit(number: str) -> str:
    """Digit to append so that `number + digit` passes Verhoeff (used by tests/fixtures)."""
    inv = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]
    c = 0
    for i, ch in enumerate(reversed(number)):
        c = _V_D[c][_V_P[(i + 1) % 8][int(ch)]]
    return str(inv[c])


_GST_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def gstin_check_char(first14: str) -> str:
    total = 0
    for i, ch in enumerate(first14):
        v = _GST_CHARS.index(ch) * (2 if i % 2 else 1)
        total += v // 36 + v % 36
    return _GST_CHARS[(36 - total % 36) % 36]


def gstin_valid(g: str) -> bool:
    return len(g) == 15 and gstin_check_char(g[:14]) == g[14]


# ---------------------------------------------------------------- recognizers
@dataclass(frozen=True)
class Recognizer:
    entity: str
    pattern: re.Pattern[str]
    validate: Callable[[str], bool] | None = None
    group: int = 0


@dataclass(frozen=True)
class Match:
    entity: str
    start: int
    end: int
    text: str
    key: str = ""  # the value this match stands for (a full name for "Ramesh"); default text

    @property
    def value(self) -> str:
        return self.key or self.text


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


RECOGNIZERS: list[Recognizer] = [
    Recognizer(
        "IN_GSTIN", re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b"), gstin_valid
    ),
    Recognizer("IN_CIN", re.compile(r"\b[LU]\d{5}[A-Z]{2}\d{4}[A-Z]{3}\d{6}\b")),
    Recognizer("IN_PAN", re.compile(r"\b[A-Z]{3}[PCHABGJLFT][A-Z]\d{4}[A-Z]\b")),
    Recognizer(
        "IN_AADHAAR",
        re.compile(r"\b[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}\b"),
        lambda s: verhoeff_valid(_digits(s)),
    ),
    Recognizer("IN_IFSC", re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")),
    Recognizer("IN_DIN", re.compile(r"(?i)\bDIN[:\s#-]*(\d{8})\b"), group=1),
    Recognizer("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
    Recognizer("IN_UPI", re.compile(r"\b[\w.-]{2,}@(?:ok)?[a-z]{2,}\b(?!\.[A-Za-z])")),
    Recognizer("IN_PHONE", re.compile(r"(?<!\d)(?:\+91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?!\d)")),
    Recognizer("IN_VEHICLE_REG", re.compile(r"\b[A-Z]{2}[ -]?\d{1,2}[ -]?[A-Z]{1,3}[ -]?\d{4}\b")),
]


# ---------------------------------------------------------------- contextual finders
# Capitalised words that end a name: legal vocabulary, institutions, places-as-institutions,
# months and days. "the accused Section 420" or "Mr. Justice Khanna" must not become names.
_STOP = frozenset(
    """
    The This That These Those A An And Or But If In On At Of For To From By With Without Under
    He She They It His Her Their I We You My Our Your Was Were Is Are Has Had Have Who Which
    Section Sections Sec Act Code Sanhita Adhiniyam Rules Rule Order Article Chapter Schedule
    Court Courts Supreme High District Sessions Magistrate Judge Justice Hon Honble Bench Tribunal
    Police Station Officer Inspector Constable Sub SHO FIR Complaint Case Matter Petition Appeal
    State Union Government Govt Republic India Indian Bank Ltd Limited Pvt Private Company Co LLP
    Corporation Authority Board Commission Ministry Department Municipal Council Society Trust
    Advocate Counsel Accused Complainant Petitioner Respondent Plaintiff Defendant Appellant
    Victim Deceased Applicant Informant Witness Client Party Parties Mr Mrs Ms Dr Shri Smt Sri
    Late Kumari Km Sh Miss
    January February March April May June July August September October November December
    Jan Feb Mar Apr Jun Jul Aug Sep Sept Oct Nov Dec
    Monday Tuesday Wednesday Thursday Friday Saturday Sunday Rs INR Lakh Lakhs Crore Crores
    No Number Flat House Plot Road Street Lane Nagar Colony Sector Block Phase Floor Tower
    RERA NCLT NCDRC IBC IPC CrPC BNS BNSS BSA Aadhaar PAN GST UPI
    """.split()  # noqa: SIM905
)
_NAME_WORD = r"(?:[A-Z][a-z]+(?:-[A-Z][a-z]+)?|[A-Z]\.)"
_NAME_AT = re.compile(rf"{_NAME_WORD}(?:\s+{_NAME_WORD}){{0,3}}")
_NAME_CUES = re.compile(
    r"(?:\b(?:Mr|Mrs|Ms|Miss|Dr|Shri|Sh|Sri|Smt|Kumari|Km|Late)\.?\s+"
    r"|\b[SDWCsdwc]\s*/\s*[Oo]\.?\s+"
    r"|\b(?i:son|daughter|wife|husband|widow|father|mother|brother|sister)\s+of\s+"
    r"|\b(?i:complainant|accused(?:\s+no\.?\s*\d+)?|petitioner|respondent|plaintiff|defendant"
    r"|appellant|victim|deceased|applicant|informant|witness|client|tenant|landlord|allottee"
    r"|buyer|seller|employer|employee|husband|wife|son|daughter|brother|sister|father|mother"
    r"|friend|neighbou?r|named|one|namely|viz\.?)"
    r"(?:\s*[,:(]\s*|\s+)(?:(?i:namely|viz\.?)\s+)?)"
)
_ORG = re.compile(
    r"\bM\s*/\s*[sS]\.?\s+((?:[A-Z][\w&.'-]*\s*){1,6}?(?:(?:Pvt|Private)\.?\s*(?:Ltd|Limited)\.?"
    r"|Ltd\.?|Limited|LLP)?)(?=[\s,;)]|$)"
    r"|\b((?:[A-Z][\w&'-]*\s+){1,5}(?:(?:Pvt|Private)\.?\s*(?:Ltd|Limited)\.?|Ltd\.|Limited|LLP))"
)
_ADDRESS_CUE = re.compile(
    r"(?i:\b(?:r\s*/\s*o|resident\s+of|residing\s+at|address(?:\s+is)?\s*:?)\s+)"
    r"|(?=(?i:\b(?:house|flat|plot|shop|h)\.?\s*no\.?\s*[:-]?\s*\w))"
)
_PIN = re.compile(r"(?<!\d)[1-9]\d{2}\s?\d{3}(?!\d)")
_ADDRESS_MAX = 160


def _clean_name(raw: str) -> str:
    words = []
    for w in raw.split():
        if w.rstrip(".") in _STOP:
            break
        words.append(w)
    while words and len(words[-1]) == 2 and words[-1].endswith("."):
        words.pop()  # a trailing initial is more likely the start of the next sentence
    name = " ".join(words)
    return name if len(name.replace(".", "").replace(" ", "")) >= 3 else ""


def find_names(text: str) -> list[Match]:
    """People introduced by a cue, then every later mention of the same person."""
    found: dict[str, list[tuple[int, int]]] = {}
    for cue in _NAME_CUES.finditer(text):
        m = _NAME_AT.match(text, cue.end())
        if not m:
            continue
        name = _clean_name(m.group(0))
        if name:
            found.setdefault(name, []).append((m.start(), m.start() + len(name)))
    if not found:
        return []
    # every mention of a full name, then of a unique first name / surname
    parts: dict[str, set[str]] = {}
    for name in found:
        for w in name.split():
            if len(w) >= 3 and not w.endswith("."):
                parts.setdefault(w, set()).add(name)
    alias = {w: next(iter(ns)) for w, ns in parts.items() if len(ns) == 1}
    out: list[Match] = []
    for name in sorted(found, key=len, reverse=True):
        for m in re.finditer(rf"(?<![\w{{]){re.escape(name)}(?![\w}}])", text):
            out.append(Match("PERSON", m.start(), m.end(), name, name))
    for w, name in alias.items():
        for m in re.finditer(rf"(?<![\w{{]){re.escape(w)}(?![\w}}])", text):
            out.append(Match("PERSON", m.start(), m.end(), w, name))
    return out


def find_organisations(text: str) -> list[Match]:
    out = []
    for m in _ORG.finditer(text):
        g = 1 if m.group(1) else 2
        name = m.group(g).strip().rstrip(",")
        if name.split()[0].rstrip(".") in _STOP or len(name) < 3:
            continue
        start = m.start(g)
        out.append(Match("ORGANIZATION", start, start + len(name), name))
    return out


def find_addresses(text: str) -> list[Match]:
    """'R/o House No. 12, Sector 5, Gurugram, Haryana - 122001' → the part after the cue."""
    out = []
    for cue in _ADDRESS_CUE.finditer(text):
        start = cue.end()
        window = text[start : start + _ADDRESS_MAX]
        pin = _PIN.search(window)
        end = start + (pin.end() if pin else _address_end(window))
        frag = text[start:end].rstrip(" ,;-")
        if len(frag) >= 6:
            out.append(Match("ADDRESS", start, start + len(frag), frag))
    return out


def _address_end(window: str) -> int:
    """End at a line break or semicolon, or at a full stop that ends a sentence rather than an
    abbreviation ('H. No.', 'St.', 'Opp.')."""
    for m in re.finditer(
        r"\n|;|\.(?=\s+[A-Z]|\s*$)|,\s+(?=(?i:aged|who|and|has|had|is|was)\b)", window
    ):
        if m.group(0) == ".":
            prev = re.search(r"(\w+)$", window[: m.start()])
            if prev and prev.group(1).isalpha() and len(prev.group(1)) <= 3:
                continue
        return m.start()
    return len(window)


CONTEXT_FINDERS: list[Callable[[str], list[Match]]] = [
    find_addresses,
    find_organisations,
    find_names,
]


def find_pii(
    text: str, recognizers: list[Recognizer] | None = None, contextual: bool = True
) -> list[Match]:
    """Return non-overlapping matches; identifiers first, then addresses, organisations, names.

    Earlier matches win overlaps. `contextual=False` keeps only the identifier patterns (used
    to check model output, where names from retrieved judgments are not client data).
    """
    taken: list[tuple[int, int]] = []
    out: list[Match] = []

    def take(m: Match) -> None:
        if any(m.start < te and ts < m.end for ts, te in taken):
            return
        if _inside_placeholder(text, m.start, m.end):
            return
        taken.append((m.start, m.end))
        out.append(m)

    for rec in recognizers or RECOGNIZERS:
        for m in rec.pattern.finditer(text):
            s, e = m.span(rec.group)
            frag = m.group(rec.group)
            if rec.validate and not rec.validate(frag):
                continue
            take(Match(rec.entity, s, e, frag))
    if contextual and recognizers is None:
        for finder in CONTEXT_FINDERS:
            for cm in finder(text):
                take(cm)
    return sorted(out, key=lambda x: x.start)


def _inside_placeholder(text: str, s: int, e: int) -> bool:
    return any(p.start() <= s and e <= p.end() for p in _PLACEHOLDER.finditer(text))


_PLACEHOLDER = re.compile(r"\{\{[A-Z][A-Z0-9_]*\}\}")


def iter_placeholders(text: str) -> Iterator[str]:
    for m in _PLACEHOLDER.finditer(text):
        yield m.group(0)
