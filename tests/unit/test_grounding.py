"""Grounding checks: uncited answers, invented figures, new law applied to old-law matters."""

from __future__ import annotations

from conftest import PRE_2024_BRIEF
from nyaya.analyzer.extract import analyze
from nyaya.common.schemas import ContextBundle, ContextPassage
from nyaya.transition.engine import decide_regime
from nyaya.verify.citations import verify_citations
from nyaya.verify.grounding import (
    check_figures,
    check_old_law_applied,
    check_sources_cited,
    figures,
)

CTX = ContextBundle(
    passages=[
        ContextPassage(
            ref_id="S1",
            canonical_id="BNS:318(4)",
            title="BNS Section 318(4)",
            text="shall be punished with imprisonment which may extend to seven years",
        ),
        ContextPassage(
            ref_id="J1", canonical_id="SC:2024:INSC:1", title="A v. B", text="Civil disputes."
        ),
    ]
)


def md(rule: str = "x", application: str = "x", conclusion: str = "x", actions: str = "") -> str:
    out = f"## ISSUE\n1. q\n\n## RULE\n{rule}\n\n## APPLICATION\n{application}\n\n"
    out += f"## CONCLUSION\n{conclusion}"
    return out + (f"\n\n## ACTION ITEMS\n- {actions}" if actions else "")


def test_answer_must_cite_a_retrieved_statute() -> None:
    assert check_sources_cited(md(rule="Cheating is punishable under Section 318(4) BNS."), CTX)
    assert check_sources_cited(md(application="Quash it [J1]."), CTX)  # a judgment is not enough
    assert not check_sources_cited(md(rule="Cheating is punishable [S1]."), CTX)
    assert not check_sources_cited(md(), ContextBundle())  # nothing retrieved: nothing to cite


def test_figures_are_normalised() -> None:
    assert set(
        figures("within 30 days, thirty days, seven (7) years, ₹40 lakh, Rs. 4,000,000")
    ) == {
        "30 day",
        "7 year",
        "₹4000000",
    }


def test_invented_deadline_fails_but_cited_or_given_figures_pass() -> None:
    brief = "The accused cheated the company of ₹40 lakh."
    invented = md(actions="File a petition within 30 days of the FIR registration date.")
    assert any("'30 days'" in e for e in check_figures(invented, CTX, brief))
    cited = md(rule="The punishment may extend to seven years [S1].")
    assert check_figures(cited, CTX, brief) == []
    uncited = md(rule="The punishment may extend to seven years.")  # right, but not cited
    assert check_figures(uncited, CTX, brief)
    given = md(conclusion="{{PERSON_1}} took Rs. 40,00,000.")
    assert check_figures(given, CTX, brief) == []


def test_old_law_matter_must_not_apply_new_section_alone() -> None:
    decision = decide_regime(analyze(PRE_2024_BRIEF), ["IPC 420", "CrPC 482"])
    bad = md(application="The court must consider a prima facie case under Section 318(4) BNS.")
    assert check_old_law_applied(bad, decision)
    good = md(application="Cheating under Section 420 IPC (now Section 318(4) BNS) is alleged.")
    assert check_old_law_applied(good, decision) == []
    rule_only = md(rule="Section 318(4) BNS.")  # RULE gives both; it is checked elsewhere
    assert check_old_law_applied(rule_only, decision) == []


def test_bare_act_and_number_is_checked_but_a_year_is_not() -> None:
    res = verify_citations("Cheating under BNS 320 and the BNSS 2023 apply.", CTX, set())
    assert [f.span for f in res.findings if f.kind == "statute"] == ["BNS 320"]
    assert res.hard_failures
