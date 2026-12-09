from datetime import date

from nyaya.common.schemas import BriefFacts, ContextBundle, ContextPassage, DateKind, EventDate
from nyaya.pii.gateway import check_integrity
from nyaya.transition.engine import decide_regime
from nyaya.verify.citations import verify_citations
from nyaya.verify.irac import check_rule_regime, render_markdown, validate_json, validate_markdown
from nyaya.verify.metrics import compute_metrics, render_metrics_block

CTX = ContextBundle(
    passages=[
        ContextPassage(
            ref_id="S1",
            canonical_id="BNS:318(4)",
            title="BNS 318(4)",
            text="whoever cheats and dishonestly induces delivery of property",
        ),
        ContextPassage(
            ref_id="J1",
            canonical_id="SC:FIX",
            title="Fixture",
            text="civil dispute without dishonest intention at inception may be quashed",
        ),
    ]
)


def test_irac_json_rejects_four_issues_and_missing_fields() -> None:
    issue = {"question": "Is it cheating?", "tag": "substantive"}
    _, rep = validate_json({"issues": [issue] * 4, "rule": "r", "application": "a"})
    assert not rep.passed and len(rep.errors) >= 2


def test_irac_markdown_order() -> None:
    assert validate_markdown(
        "## ISSUE\n1. x is it\n## RULE\nr\n## APPLICATION\na\n## CONCLUSION\nc"
    ).passed
    bad = validate_markdown("## RULE\nr\n## ISSUE\n1. x\n## APPLICATION\na\n## CONCLUSION\nc")
    assert not bad.passed


def test_rendered_markdown_round_trips() -> None:
    ans, _ = validate_json(
        {
            "issues": [{"question": "Whether X", "tag": "procedural"}],
            "rule": "r",
            "application": "a",
            "conclusion": "c",
            "action_items": ["do"],
        }
    )
    assert ans is not None and validate_markdown(render_markdown(ans)).passed


def test_citations_good_unknown_and_reporter() -> None:
    text = (
        "Cheating that dishonestly induces delivery of property is punishable [S1]. "
        "A civil dispute without dishonest intention may be quashed [J1]. "
        "See also [J9] and (2019) 5 SCC 123."
    )
    r = verify_citations(text, CTX)
    kinds = {(f.kind, f.resolved) for f in r.findings}
    assert ("id", True) in kinds and ("id", False) in kinds and ("reporter", False) in kinds
    assert len(r.hard_failures) == 2
    assert "[J9]" not in r.cleaned_text and "[citation removed: unverified]" in r.cleaned_text
    assert r.existence == 0.5


def test_statute_mentions_checked_against_allowed() -> None:
    r = verify_citations("Under Section 318(4) BNS and Section 999 BNS.", CTX)
    assert [f.resolved for f in r.findings if f.kind == "statute"] == [True, False]
    assert r.hard_failures == [
        "'Section 999 BNS' is not in the retrieved sections or the crosswalk"
    ]


def test_statute_mentions_with_act_before_section_are_checked() -> None:
    # Real Qwen 2.5 output: "BNS Section 320" escaped the check when only one order matched.
    r = verify_citations("Cheating under BNS Section 318(4). Also BNS Section 320.", CTX)
    statute = [(f.span, f.resolved) for f in r.findings if f.kind == "statute"]
    assert statute == [("BNS Section 318(4)", True), ("BNS Section 320", False)]
    assert len(r.hard_failures) == 1


def test_rule_regime_check_and_metrics_block() -> None:
    d = decide_regime(
        BriefFacts(
            dates=[
                EventDate(kind=DateKind.OFFENCE, value=date(2023, 1, 1)),
                EventDate(kind=DateKind.FIR, value=date(2023, 2, 1)),
            ]
        )
    )
    md = "## ISSUE\n1. q?\n## RULE\nSection 420 IPC applies.\n## APPLICATION\na\n## CONCLUSION\nc"
    errs = check_rule_regime(md, d)
    assert errs == ["pre-transition matter: RULE must give the BNS counterpart (crosswalk)"]
    m = compute_metrics(
        decision=d,
        rule_errors=errs,
        citations=verify_citations(md, CTX),
        irac_passed=True,
        pii=check_integrity("", ""),
        adapter="lora-criminal@0.0.0",
        base_model="Qwen2.5-7B",
        corpus_snapshot="test",
        request_id="r1",
    )
    block = render_metrics_block(m)
    assert block.startswith("```yaml\nsystem_quality_metrics:") and block.endswith("```")
    assert "statutory_alignment: MISALIGNED" in block
