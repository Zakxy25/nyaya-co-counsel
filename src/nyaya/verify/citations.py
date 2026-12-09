"""Citation Verifier (proposal §9.7, hard gate).

The model may cite authorities only by context ID ([S1], [J3]). This module:

1. finds every citation-like span: ID refs, free-text law-report citations, statute mentions;
2. resolves each one: an ID must exist in the context bundle; a statute mention must be in the
   bundle or in the transition engine's crosswalk output; a free-text law-report citation is
   never trusted (the model must not write volumes or pages);
3. scores support of each ID-cited claim with a pluggable `SupportScorer` (NLI model in P2;
   a lexical baseline here so the pipeline and tests run without a GPU);
4. returns a cleaned answer with unresolvable citations stripped, plus counts for metrics.
"""

from __future__ import annotations

import re
from typing import Protocol

from pydantic import BaseModel, Field

from nyaya.common.schemas import ContextBundle
from nyaya.verify.acts import mentions

ID_REF = re.compile(r"\[([SJ]\d+)\]")
REPORTER = re.compile(
    r"\(\d{4}\)\s*\d+\s*SCC\s*(?:\(Cri\)\s*)?\d+"
    r"|AIR\s*\d{4}\s*(?:SC|[A-Z][a-z]+)\s*\d+"
    r"|\[\d{4}\]\s*\d+\s*SCR\s*\d+"
    r"|\d{4}\s*INSC\s*\d+"
    r"|\d{4}\s*SCC\s*OnLine\s*\w+\s*\d+"
)
_WORD = re.compile(r"[a-z]{4,}")


class SupportScorer(Protocol):
    def score(self, premise: str, hypothesis: str) -> float: ...


class LexicalSupportScorer:
    """Baseline: fraction of the claim's content words found in the passage.

    Placeholder for the NLI cross-encoder planned in P2. It is deliberately conservative and
    only good enough to wire the gate; do not report its numbers as entailment results.
    """

    def score(self, premise: str, hypothesis: str) -> float:
        h = set(_WORD.findall(re.sub(ID_REF, "", hypothesis).lower()))
        if not h:
            return 0.0
        p = set(_WORD.findall(premise.lower()))
        return len(h & p) / len(h)


class CitationFinding(BaseModel):
    span: str
    kind: str  # id | reporter | statute
    resolved: bool
    grounded: bool = False
    support: float | None = None
    reason: str | None = None


class VerificationResult(BaseModel):
    findings: list[CitationFinding] = Field(default_factory=list)
    cleaned_text: str
    hard_failures: list[str] = Field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.findings)

    @property
    def existence(self) -> float:
        return 1.0 if not self.findings else sum(f.resolved for f in self.findings) / self.total

    @property
    def grounding(self) -> float:
        return 1.0 if not self.findings else sum(f.grounded for f in self.findings) / self.total


def _section_allowed(sid: str, allowed: set[str]) -> bool:
    """Exact match, or the same provision at another level of detail.

    "BNS:318" is covered when "BNS:318(4)" is allowed (the model named the whole section), and
    "BNS:103(1)" when "BNS:103" is allowed (the model named a sub-section of an allowed
    section). A sibling sub-section is NOT covered: "BNS:318(1)" does not match "BNS:318(4)".
    """
    if sid in allowed or sid.split("(")[0] in allowed:
        return True
    return "(" not in sid and any(a.startswith(sid + "(") for a in allowed)


def _sentences(text: str) -> list[str]:
    return re.split(r"(?<=[.;])\s+|\n+", text)


def verify_citations(
    text: str,
    context: ContextBundle,
    allowed_sections: set[str] | None = None,
    scorer: SupportScorer | None = None,
    support_threshold: float = 0.35,
) -> VerificationResult:
    scorer = scorer or LexicalSupportScorer()
    refs = context.by_ref()
    allowed = {c for c in (allowed_sections or set())}
    allowed |= {p.canonical_id for p in context.passages if p.ref_id.startswith("S")}
    findings: list[CitationFinding] = []
    hard: list[str] = []
    cleaned = text

    for sent in _sentences(text):
        for m in ID_REF.finditer(sent):
            rid = m.group(1)
            if rid not in refs:
                findings.append(
                    CitationFinding(span=m.group(0), kind="id", resolved=False, reason="unknown ID")
                )
                hard.append(f"{rid} is not in the context bundle")
                cleaned = cleaned.replace(m.group(0), "")
                continue
            s = scorer.score(refs[rid].text, sent)
            findings.append(
                CitationFinding(
                    span=m.group(0),
                    kind="id",
                    resolved=True,
                    grounded=s >= support_threshold,
                    support=round(s, 3),
                    reason=None if s >= support_threshold else "weak support",
                )
            )

    for m in REPORTER.finditer(text):
        findings.append(
            CitationFinding(
                span=m.group(0), kind="reporter", resolved=False, reason="free-text reporter cite"
            )
        )
        hard.append(f"model wrote a law-report citation itself: {m.group(0)!r}")
        cleaned = cleaned.replace(m.group(0), "[citation removed: unverified]")

    for men in mentions(text):
        if men.act is None:
            # An Act outside the sources (e.g. the Negotiable Instruments Act): nothing to
            # check the section against, so it may be invented, repealed or mis-numbered.
            findings.append(
                CitationFinding(
                    span=men.span, kind="statute", resolved=False, reason="Act not in sources"
                )
            )
            msg = (
                f"{men.span!r} cites the {men.act_name}, which is not in the app's sources, "
                "so the section cannot be checked"
            )
            if msg not in hard:
                hard.append(msg)
            continue
        for sid in men.sections:
            ok = _section_allowed(sid, allowed)
            findings.append(
                CitationFinding(
                    span=men.span,
                    kind="statute",
                    resolved=ok,
                    grounded=ok,
                    reason=None if ok else "section not in retrieved context or crosswalk",
                )
            )
            where = repr(men.span) if len(men.sections) == 1 else f"{sid} in {men.span!r}"
            msg = f"{where} is not in the retrieved sections or the crosswalk"
            if not ok and msg not in hard:
                # Hard gate (§9.7, G3): a section the sources do not contain may be invented
                # or mis-numbered. It triggers the repair pass, then the pipeline fails closed.
                hard.append(msg)

    return VerificationResult(findings=findings, cleaned_text=cleaned, hard_failures=hard)
