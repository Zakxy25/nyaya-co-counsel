"""Statutory Transition Engine (proposal §9.4). Deterministic; the LLM never decides the regime.

Rules implemented (each needs SME sign-off, see docs/adr/0003):

* Substantive law follows the date of the offence. Offence before 1 July 2024 → IPC, with a
  mandatory BNS crosswalk. On/after → BNS. An offence spanning the date (continuing offence)
  is flagged for human review rather than guessed.
* Procedure: proceedings pending immediately before 1 July 2024 continue under CrPC
  (BNSS §531(2)(a) savings). Otherwise BNSS applies, even where the offence predates it.
* Evidence follows the procedural position (IEA for saved proceedings, else BSA), subject to
  SME confirmation of the BSA repeal-and-savings provision.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, Field

from nyaya.common.schemas import BriefFacts, DateKind
from nyaya.knowledge.crosswalk import (
    NEW_TO_OLD_ACT,
    Crosswalk,
    CrosswalkRow,
    crosswalk_id_or_none,
    load_crosswalk,
)

TRANSITION_DATE = date(2024, 7, 1)


class Regime(StrEnum):
    OLD = "OLD"  # IPC / CrPC / IEA
    NEW = "NEW"  # BNS / BNSS / BSA
    REVIEW = "REVIEW"  # cannot be decided safely; route to an advocate


class RegimeDecision(BaseModel):
    substantive: Regime
    procedure: Regime
    evidence: Regime
    primary_acts: list[str]
    crosswalk_required: bool
    reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    mapped_sections: list[CrosswalkRow] = Field(default_factory=list)

    @property
    def needs_review(self) -> bool:
        return Regime.REVIEW in (self.substantive, self.procedure, self.evidence)


def _acts(sub: Regime, proc: Regime, ev: Regime) -> list[str]:
    pick = {
        "sub": {Regime.OLD: "IPC", Regime.NEW: "BNS"},
        "proc": {Regime.OLD: "CrPC", Regime.NEW: "BNSS"},
        "ev": {Regime.OLD: "IEA", Regime.NEW: "BSA"},
    }
    out = []
    for kind, r in (("sub", sub), ("proc", proc), ("ev", ev)):
        if r in pick[kind]:
            out.append(pick[kind][r])
    return out


def decide_regime(
    facts: BriefFacts,
    sections_in_issue: list[str] | None = None,
    crosswalk: Crosswalk | None = None,
) -> RegimeDecision:
    cw = crosswalk or load_crosswalk()
    reasons: list[str] = []
    warnings: list[str] = []

    offence = facts.first(DateKind.OFFENCE)
    fir = facts.first(DateKind.FIR)
    if offence is None and fir is not None and fir.value < TRANSITION_DATE:
        # An offence is committed before its FIR is registered, so a pre-transition FIR
        # dates the offence before 1 July 2024 too, even when the brief gives no offence date.
        substantive = Regime.OLD
        reasons.append(
            f"No offence date given, but the FIR was registered on {fir.value}, before "
            f"{TRANSITION_DATE}, so the offence was too: IPC applies."
        )
    elif offence is None:
        substantive = Regime.REVIEW
        warnings.append("No offence date found in brief; regime cannot be decided.")
    elif offence.end is not None and offence.value < TRANSITION_DATE <= offence.end:
        substantive = Regime.REVIEW
        warnings.append(
            f"Offence period {offence.value}→{offence.end} straddles {TRANSITION_DATE}; "
            "continuing-offence analysis needs advocate review."
        )
    elif offence.value < TRANSITION_DATE:
        substantive = Regime.OLD
        reasons.append(f"Offence date {offence.value} is before {TRANSITION_DATE}: IPC applies.")
    else:
        substantive = Regime.NEW
        reasons.append(f"Offence date {offence.value} is on/after {TRANSITION_DATE}: BNS applies.")

    pending = facts.proceeding_pending_before_transition
    if pending is None and fir is not None:
        pending = fir.value < TRANSITION_DATE
    if pending is True:
        procedure = Regime.OLD
        reasons.append("Proceeding pending before 1 July 2024: CrPC continues (BNSS §531 savings).")
    elif pending is False:
        procedure = Regime.NEW
        reasons.append("Proceeding commenced on/after 1 July 2024: BNSS applies.")
    elif substantive == Regime.NEW:
        procedure = Regime.NEW
        reasons.append("Post-transition offence, so any proceeding necessarily began under BNSS.")
    else:
        procedure = Regime.REVIEW
        warnings.append(
            "Pre-transition offence but no FIR/proceeding date; procedure unclear."
            if substantive == Regime.OLD
            else "No FIR/proceeding date found either; procedure unclear."
        )

    evidence = procedure  # see module docstring

    mapped: list[CrosswalkRow] = []
    for raw in sections_in_issue or []:
        sid = crosswalk_id_or_none(raw)
        if sid is None:
            warnings.append(
                f"{raw!r} is not an IPC, CrPC, Evidence Act, BNS, BNSS or BSA section; "
                "it has no old/new-law mapping."
            )
            continue
        act = sid.split(":")[0]
        if act in NEW_TO_OLD_ACT:
            rows = cw.backward(sid)
        else:
            row = cw.forward(sid)
            rows = [row] if row else []
        if not rows:
            warnings.append(f"{sid}: no crosswalk row; mapping must be researched manually.")
        for r in rows:
            if r.caution:
                warnings.append(r.caution)
            if r.mapping_type.value in {"split", "merged", "replaced", "repealed", "new"}:
                warnings.append(
                    f"{r.old or '(new)'}→{r.new or '(none)'} is a {r.mapping_type.value} mapping; "
                    "precedent under the old section may not carry over directly."
                )
        mapped.extend(rows)

    return RegimeDecision(
        substantive=substantive,
        procedure=procedure,
        evidence=evidence,
        primary_acts=_acts(substantive, procedure, evidence),
        crosswalk_required=Regime.OLD in (substantive, procedure, evidence),
        reasons=reasons,
        warnings=warnings,
        mapped_sections=mapped,
    )


def assume_current_law(decision: RegimeDecision) -> RegimeDecision:
    """Draft mode: decide every undecided part as the current law (BNS / BNSS / BSA).

    Used only when the user has chosen draft mode; strict mode routes such briefs to an
    advocate instead. The assumption is stated in the regime block and in a warning.
    """
    if not decision.needs_review:
        return decision
    sub, proc, ev = (
        Regime.NEW if r == Regime.REVIEW else r
        for r in (decision.substantive, decision.procedure, decision.evidence)
    )
    assumed = [
        name
        for name, r in (
            ("substantive law", decision.substantive),
            ("procedure", decision.procedure),
            ("evidence", decision.evidence),
        )
        if r == Regime.REVIEW
    ]
    reason = (
        f"Not decidable from the brief, so ASSUMED to be the current law (in force from "
        f"{TRANSITION_DATE}): {', '.join(assumed)}."
    )
    return decision.model_copy(
        update={
            "substantive": sub,
            "procedure": proc,
            "evidence": ev,
            "primary_acts": _acts(sub, proc, ev),
            "crosswalk_required": Regime.OLD in (sub, proc, ev),
            "reasons": [*decision.reasons, reason],
        }
    )


def render_regime_block(decision: RegimeDecision) -> str:
    """The binding instruction block injected into the prompt (§9.4)."""
    lines = ['<regime_decision binding="true">']
    lines.append(f"PRIMARY ACTS: {', '.join(decision.primary_acts) or 'UNDECIDED'}")
    for r in decision.reasons:
        lines.append(f"- {r}")
    if decision.crosswalk_required:
        lines.append("You MUST state each old-law section alongside its new-law counterpart.")
    for row in decision.mapped_sections:
        lines.append(
            f"  {row.old or '(none)'} → {', '.join(row.new) or '(none)'} "
            f"[{row.mapping_type.value}] {row.subject}"
        )
        if row.note:
            lines.append(f"    change (official comparison table): {row.note}")
    for w in decision.warnings:
        lines.append(f"! {w}")
    lines.append("</regime_decision>")
    return "\n".join(lines)
