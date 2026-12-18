"""PII Gateway and placeholder integrity (proposal §9.1, §9.8).

Design change from the proposal (see docs/adr/0002): strict multiset equality between input
and output tokens is the wrong test, because a correct answer may mention a party many times
or not at all. The integrity gate instead fails if the output

  1. contains a token that never appeared in the input (invented or altered token),
  2. contains a malformed token (``{{person_1}}``, ``{{PERSON_1}``, ``{ {PERSON_1}}`` …),
  3. omits a token the caller marked as required (e.g. the parties), or
  4. contains raw PII: an identifier pattern (Aadhaar, PAN, phone …) or any original value
     that the gateway masked in the input (a client's name or address re-appearing).

Names are checked by value, not by the name finder: an answer quoting "Mr. Justice Khanna"
from a retrieved judgment is not a leak, but "Ramesh Kumar" after he was masked is.
"""

from __future__ import annotations

import re
from collections import Counter

from pydantic import BaseModel, Field

from nyaya.pii.recognizers import Match, find_pii, iter_placeholders

# Anything that looks like an attempt at a token: braces around a name, or a bare
# ENTITY_n followed by closing braces. Candidates that are not well-formed are violations.
_MALFORMED = re.compile(
    r"\{+\s*[A-Za-z][A-Za-z0-9_ ]*\s*\}*|(?<![{A-Za-z0-9_])[A-Z][A-Z0-9_]*_\d+\}+"
)
_WELL_FORMED = re.compile(r"\{\{[A-Z][A-Z0-9_]*\}\}")


class AnonymizationResult(BaseModel):
    text: str
    mapping: dict[str, str] = Field(
        description="token → original; goes to the vault, never the LLM"
    )
    detected: list[str] = Field(default_factory=list)


def anonymize(text: str, existing: dict[str, str] | None = None) -> AnonymizationResult:
    """Replace detected PII with numbered tokens. Same value → same token (per matter)."""
    mapping = dict(existing or {})
    reverse = {v: k for k, v in mapping.items()}
    counters: Counter[str] = Counter()
    for tok in mapping:
        ent, _, n = tok.strip("{}").rpartition("_")
        if n.isdigit():
            counters[ent] = max(counters[ent], int(n))

    matches: list[Match] = find_pii(text)
    out, last = [], 0
    for m in matches:
        if m.value in reverse:
            tok = reverse[m.value]
        else:
            counters[m.entity] += 1
            tok = f"{{{{{m.entity}_{counters[m.entity]}}}}}"
            mapping[tok] = m.value
            reverse[m.value] = tok
        out.append(text[last : m.start])
        out.append(tok)
        last = m.end
    out.append(text[last:])
    return AnonymizationResult(
        text="".join(out), mapping=mapping, detected=sorted({m.entity for m in matches})
    )


def token_inventory(text: str) -> Counter[str]:
    return Counter(iter_placeholders(text))


class IntegrityReport(BaseModel):
    preserved: bool
    invented_tokens: list[str] = Field(default_factory=list)
    malformed_tokens: list[str] = Field(default_factory=list)
    missing_required: list[str] = Field(default_factory=list)
    raw_pii_leaks: list[str] = Field(default_factory=list, description="entity types only")

    @property
    def status(self) -> str:
        return "PRESERVED" if self.preserved else "VIOLATED"


def check_integrity(
    input_text: str,
    output_text: str,
    required: set[str] | None = None,
    vault: dict[str, str] | None = None,
) -> IntegrityReport:
    allowed = set(token_inventory(input_text))
    used = set(token_inventory(output_text))
    invented = sorted(used - allowed)
    malformed = sorted(
        {
            m.group(0)
            for m in _MALFORMED.finditer(output_text)
            if not _WELL_FORMED.fullmatch(m.group(0))
        }
    )
    missing = sorted((required or set()) - used)
    leaks_found = {m.entity for m in find_pii(output_text, contextual=False)}
    for tok, original in (vault or {}).items():
        if len(original) >= 3 and re.search(
            rf"(?<!\w){re.escape(original)}(?!\w)", output_text, re.I
        ):
            leaks_found.add(tok.strip("{}").rpartition("_")[0])
    leaks = sorted(leaks_found)
    return IntegrityReport(
        preserved=not (invented or malformed or missing or leaks),
        invented_tokens=invented,
        malformed_tokens=malformed,
        missing_required=missing,
        raw_pii_leaks=leaks,
    )


def reidentify(text: str, mapping: dict[str, str]) -> str:
    """UI-side only, for authorised users (§9.1). Never called inside the model boundary."""
    return _WELL_FORMED.sub(lambda m: mapping.get(m.group(0), m.group(0)), text)
