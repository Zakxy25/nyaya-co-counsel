"""eval-lite: deterministic gates on golden/example cases, runnable in CI without a GPU.

Checks the parts of the system that do not need the model: regime decision, crosswalk
mapping, and IBC maintainability. Model-dependent metrics are added when M1 exists (P3).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from eval.golden_schema import GoldenCase
from nyaya.analyzer.extract import analyze
from nyaya.transition.engine import decide_regime
from nyaya.transition.limitation import ibc_maintainability


def check(case: GoldenCase) -> list[str]:
    fails: list[str] = []
    exp = case.expected
    if exp.primary_acts is not None or exp.needs_review:
        d = decide_regime(analyze(case.brief), case.sections_in_issue)
        if d.needs_review != exp.needs_review:
            fails.append(f"needs_review={d.needs_review}, expected {exp.needs_review}")
        if exp.primary_acts is not None and d.primary_acts != exp.primary_acts:
            fails.append(f"primary_acts={d.primary_acts}, expected {exp.primary_acts}")
        got = {s for r in d.mapped_sections for s in r.new}
        missing = set(exp.crosswalk_new_sections) - got
        if missing:
            fails.append(f"crosswalk missing {sorted(missing)}")
    if exp.ibc:
        e = exp.ibc
        m = ibc_maintainability(
            e.section,
            e.default_date,
            e.default_amount_inr,
            e.filing_date,
            e.demand_notice_delivered,
        )
        if m.maintainable != e.maintainable:
            fails.append(f"maintainable={m.maintainable}, expected {e.maintainable}: {m.blockers}")
        joined = " ".join(m.blockers).lower()
        for kw in e.blocker_keywords:
            if kw.lower() not in joined:
                fails.append(f"blocker keyword {kw!r} not found in {m.blockers}")
    return fails


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, required=True)
    args = ap.parse_args()
    files = sorted(args.cases.glob("*.json"))
    total, failed = 0, 0
    for f in files:
        case = GoldenCase.model_validate(json.loads(f.read_text("utf-8")))
        total += 1
        fails = check(case)
        status = "PASS" if not fails else "FAIL"
        print(f"{status}  {case.id}  [{case.status.value}]")
        for x in fails:
            print(f"      - {x}")
        failed += bool(fails)
    print(f"\n{total - failed}/{total} passed")
    return 1 if failed or not total else 0


if __name__ == "__main__":
    sys.exit(main())
