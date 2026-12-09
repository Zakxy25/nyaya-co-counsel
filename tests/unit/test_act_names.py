"""Every way an answer names an Act or section resolves to one ID, or is flagged."""

from __future__ import annotations

import pytest

from nyaya.common.schemas import ContextBundle, ContextPassage
from nyaya.verify.acts import mentions
from nyaya.verify.citations import verify_citations
from nyaya.verify.irac import check_rule_regime


@pytest.mark.parametrize(
    ("text", "act", "sections"),
    [
        ("Section 420 of the Bharatiya Nyaya Sanhita, 2023", "BNS", ("BNS:420",)),
        ("Sections 66A and 66B of the IT Act, 2000", "ITA", ("ITA:66A", "ITA:66B")),
        ("BNS Sections 308(1) and 351(1)", "BNS", ("BNS:308(1)", "BNS:351(1)")),
        ("Section 66C of the Information Technology Act", "ITA", ("ITA:66C",)),
        ("section 7 of the IBC", "IBC", ("IBC:7",)),
        ("Section 2 of the Companies Act, 2013", "CA2013", ("CA2013:2",)),
        ("Section 482 of the Code of Criminal Procedure", "CrPC", ("CrPC:482",)),
        ("IPC 420", "IPC", ("IPC:420",)),
        ("Section 138 of the Negotiable Instruments Act, 1881", None, ("138",)),
    ],
)
def test_forms_resolve(text: str, act: str | None, sections: tuple[str, ...]) -> None:
    (m,) = mentions(text)
    assert (m.act, m.sections) == (act, sections)


def test_a_year_after_an_act_is_not_a_section() -> None:
    assert mentions("The BNSS 2023 and the BNS, 2023 apply.") == []


CTX = ContextBundle(
    passages=[
        ContextPassage(ref_id="S1", canonical_id="BSA:63(1)", title="BSA 63(1)", text="x"),
        ContextPassage(ref_id="S2", canonical_id="ITA:66D", title="ITA 66D", text="x"),
    ]
)


def test_screenshot_answer_is_caught() -> None:
    """Real Qwen 2.5 output (2026-12-09) that passed: BNS 420 does not exist, IT Act 66A was
    struck down, and 66B was never retrieved."""
    text = (
        "Rahul should consider filing a complaint under Sections 66A and 66B of the IT Act, "
        "2000, and Section 420 of the Bharatiya Nyaya Sanhita, 2023."
    )
    res = verify_citations(text, CTX)
    assert len(res.hard_failures) == 3
    assert any("ITA:66A" in e for e in res.hard_failures)
    assert any("Bharatiya Nyaya Sanhita" in e for e in res.hard_failures)


def test_retrieved_it_act_section_passes_and_unknown_act_fails() -> None:
    ok = verify_citations("Cheating by personation online: Section 66D of the IT Act [S2].", CTX)
    assert ok.hard_failures == []
    for text in (
        "A cheque bounce falls under Section 138 of the NI Act.",
        "See Section 138 of the Negotiable Instruments Act, 1881.",
    ):
        bad = verify_citations(text, CTX)
        assert len(bad.hard_failures) == 1 and "not in the app's sources" in bad.hard_failures[0]


def test_rule_check_accepts_full_act_names() -> None:
    from nyaya.transition.engine import Regime, RegimeDecision

    d = RegimeDecision(
        substantive=Regime.NEW,
        procedure=Regime.NEW,
        evidence=Regime.NEW,
        primary_acts=["BNS", "BNSS", "BSA"],
        crosswalk_required=False,
    )
    md = "## RULE\nExtortion is defined in Section 308 of the Bharatiya Nyaya Sanhita, 2023.\n"
    assert check_rule_regime(md, d) == []


def test_rera_and_consumer_protection_act_are_known() -> None:
    found = mentions(
        "Section 18 of the RERA Act, Section 35 of the Consumer Protection Act, 2019 and "
        "Section 12 of the Consumer Protection Act, 1986."
    )
    assert [(m.act, m.sections) for m in found] == [
        ("RERA", ("RERA:18",)),
        ("CPA", ("CPA:35",)),
        (None, ("12",)),  # the repealed 1986 Act is not in the sources
    ]
