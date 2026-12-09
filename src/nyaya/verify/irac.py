"""IRAC schema validator (proposal §9.8, hard gate)."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field, ValidationError

from nyaya.common.schemas import IRACAnswer
from nyaya.transition.engine import RegimeDecision
from nyaya.verify.acts import names

HEADERS = ("ISSUE", "RULE", "APPLICATION", "CONCLUSION")
_HEADER_RE = re.compile(
    r"^#{1,3}\s*(ISSUES?|RULES?|APPLICATION|CONCLUSION|ACTION ITEMS)\s*$", re.I | re.M
)


class IRACReport(BaseModel):
    passed: bool
    errors: list[str] = Field(default_factory=list)


def render_markdown(ans: IRACAnswer) -> str:
    issues = "\n".join(f"{i}. {x.question} *({x.tag.value})*" for i, x in enumerate(ans.issues, 1))
    parts = [
        f"## ISSUE\n{issues}",
        f"## RULE\n{ans.rule}",
        f"## APPLICATION\n{ans.application}",
        f"## CONCLUSION\n{ans.conclusion}",
    ]
    if ans.action_items:
        parts.append("## ACTION ITEMS\n" + "\n".join(f"- {a}" for a in ans.action_items))
    return "\n\n".join(parts)


def validate_json(raw: str | dict[str, object]) -> tuple[IRACAnswer | None, IRACReport]:
    try:
        ans = (
            IRACAnswer.model_validate_json(raw)
            if isinstance(raw, str)
            else IRACAnswer.model_validate(raw)
        )
    except ValidationError as e:
        errs = [f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()]
        return None, IRACReport(passed=False, errors=errs)
    return ans, IRACReport(passed=True)


def validate_markdown(text: str) -> IRACReport:
    found = [m.group(1).upper().rstrip("S") for m in _HEADER_RE.finditer(text)]
    found = [h for h in found if h != "ACTION ITEM"]
    errors: list[str] = []
    if found != list(HEADERS):
        errors.append(f"expected headers {list(HEADERS)} in order, found {found}")
    sections = _split(text)
    for h in HEADERS:
        if h in sections and not sections[h].strip():
            errors.append(f"{h} section is empty")
    if "ISSUE" in sections:
        n = len(re.findall(r"^\s*(?:\d+[.)]|[-*])\s+\S", sections["ISSUE"], re.M))
        if not 1 <= n <= 3:
            errors.append(f"ISSUE must list 1-3 issues, found {n}")
    return IRACReport(passed=not errors, errors=errors)


def _split(text: str) -> dict[str, str]:
    marks = list(_HEADER_RE.finditer(text))
    out: dict[str, str] = {}
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        key = m.group(1).upper().rstrip("S")
        out[key if key != "ACTION ITEM" else "ACTION ITEMS"] = text[m.end() : end]
    return out


def rule_section(text: str) -> str:
    return _split(text).get("RULE", "")


def check_rule_regime(text: str, decision: RegimeDecision) -> list[str]:
    """RULE must name the primary substantive act, and both old and new where crosswalk applies."""
    rule = rule_section(text)
    errs: list[str] = []
    mentions = {a for a in ("BNSS", "BNS", "BSA", "IPC", "CrPC", "IEA") if names(a).search(rule)}
    sub = decision.primary_acts[0] if decision.primary_acts else None
    if sub in {"BNS", "IPC"} and sub not in mentions:
        errs.append(f"RULE does not cite the primary substantive act {sub}")
    if sub == "IPC" and "BNS" not in mentions:
        errs.append("pre-transition matter: RULE must give the BNS counterpart (crosswalk)")
    return errs
