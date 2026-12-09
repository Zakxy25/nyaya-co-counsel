"""Indian PII recognizers (proposal §9.1).

Standalone regex + checksum recognizers so the gateway works without Presidio. The same
patterns are wrapped as Presidio `PatternRecognizer`s in `presidio_adapter.py` (later phase).
Checksums cut false positives: Aadhaar uses Verhoeff, GSTIN uses its mod-36 check character.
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
    Recognizer("IN_UPI", re.compile(r"\b[\w.-]{2,}@(?:ok)?[a-z]{2,}\b")),
    Recognizer("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    Recognizer("IN_PHONE", re.compile(r"(?<!\d)(?:\+91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?!\d)")),
    Recognizer("IN_VEHICLE_REG", re.compile(r"\b[A-Z]{2}[ -]?\d{1,2}[ -]?[A-Z]{1,3}[ -]?\d{4}\b")),
]


def find_pii(text: str, recognizers: list[Recognizer] | None = None) -> list[Match]:
    """Return non-overlapping matches; earlier recognizers in the list win overlaps."""
    taken: list[tuple[int, int]] = []
    out: list[Match] = []
    for rec in recognizers or RECOGNIZERS:
        for m in rec.pattern.finditer(text):
            s, e = m.span(rec.group)
            frag = m.group(rec.group)
            if rec.validate and not rec.validate(frag):
                continue
            if any(s < te and ts < e for ts, te in taken):
                continue
            if _inside_placeholder(text, s, e):
                continue
            taken.append((s, e))
            out.append(Match(rec.entity, s, e, frag))
    return sorted(out, key=lambda x: x.start)


def _inside_placeholder(text: str, s: int, e: int) -> bool:
    return any(p.start() <= s and e <= p.end() for p in _PLACEHOLDER.finditer(text))


_PLACEHOLDER = re.compile(r"\{\{[A-Z][A-Z0-9_]*\}\}")


def iter_placeholders(text: str) -> Iterator[str]:
    for m in _PLACEHOLDER.finditer(text):
        yield m.group(0)
