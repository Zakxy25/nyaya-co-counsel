"""India Code parsing. Each case is a pattern seen in the real India Code records."""

from nyaya.common.schemas import ContextBundle
from nyaya.ingestion.indiacode import ActSpec, html_to_text, parse_act, split_subsections
from nyaya.verify.citations import verify_citations


def nums(text: str) -> list[str | None]:
    return [n for n, _ in split_subsections(text)]


def test_html_to_text_breaks_and_entities() -> None:
    raw = '<span style="x"></span>(1) A&amp;B<br/><hr/> <i>Explanation.</i>—C'
    assert html_to_text(raw) == "(1) A&B\nExplanation.—C"


def test_plain_subsections_keep_explanations_with_their_subsection() -> None:
    text = "(1) Whoever deceives is said to cheat.\nExplanation.—Concealment.\n(2) Punishment."
    parts = split_subsections(text)
    assert [n for n, _ in parts] == ["1", "2"]
    assert "Explanation" in parts[0][1]


def test_amendment_markers_and_missing_space() -> None:
    assert nums("(1) A.\n1[(2) B.\n2 [(3) C.\n3(4) D.\n(5)The E.") == ["1", "2", "3", "4", "5"]


def test_inserted_and_omitted_subsections() -> None:
    assert nums("(1) A.\n(2) B.\n(2A) C.\n(4) D.") == ["1", "2", "2A", "4"]


def test_subsection_starting_mid_line() -> None:
    assert nums("(1) A plan. (2) After approval, B.") == ["1", "2"]
    assert nums("1[11A. Disposal of applications.--(1) Where X.\n(2) Y.") == [None, "1", "2"]


def test_wrapped_cross_reference_is_not_a_subsection() -> None:
    text = "(1) A.\n(2) B.\n(3) The report under sub-section\n(8) by a person other than X.\n(4) C."
    assert nums(text) == ["1", "2", "3", "4"]


def test_subsection_opening_with_a_clause() -> None:
    assert nums("(1) A.\n(2) (a) No officer shall B.") == ["1", "2"]


def test_numbered_explanation_clauses_keep_section_whole() -> None:
    text = (
        "Whoever counterfeits coin shall be punished.\n"
        "Explanation.—For the purposes of this Chapter,—\n"
        "(1) the expression “bank-note” means X;\n(2) “coin” means Y."
    )
    assert nums(text) == [None]


def test_definitions_section_splits_after_intro_line() -> None:
    text = (
        'In this Act, unless the context otherwise requires,--\n(1) "a" means A;\n(2) "b" means B;'
    )
    assert nums(text) == [None, "1", "2"]


def test_parse_act_builds_subsection_ids_with_heading() -> None:
    spec = ActSpec(code="BNS", title="BNS", act_id="X")
    records = [
        {
            "uuid": "u1",
            "title": "Cheating.",
            "section_number": "318",
            "order_number": "2",
            "html": "(1) Whoever deceives is said to cheat.<br/>(4) Whoever cheats and induces.",
            "handle_uri": "",
        },
        {
            "uuid": "u2",
            "title": "Saving of inherent powers of High Court.",
            "section_number": "528",
            "order_number": "3",
            "html": "Nothing in this Sanhita shall limit the inherent powers.",
            "handle_uri": "",
        },
        {"uuid": "u3", "title": "Schedule", "section_number": "", "order_number": "1", "html": "x"},
    ]
    docs = {d.canonical_id: d for d in parse_act(spec, records)}
    assert set(docs) == {"BNS:318(1)", "BNS:318(4)", "BNS:528"}
    assert docs["BNS:318(4)"].title == "BNS Section 318(4): Cheating"
    assert docs["BNS:528"].source_url == "https://indiacode.gov.in/items/u2"


# ---------------------------------------------------------------- section matching
def _statute_ok(text: str, allowed: set[str]) -> bool:
    res = verify_citations(text, ContextBundle(), allowed_sections=allowed)
    return all(f.resolved for f in res.findings if f.kind == "statute")


def test_whole_section_matches_allowed_subsection() -> None:
    assert _statute_ok("Cheating is punishable under Section 318 BNS.", {"BNS:318(4)"})


def test_subsection_matches_allowed_whole_section() -> None:
    assert _statute_ok("Murder is punishable under Section 103(1) BNS.", {"BNS:103"})


def test_sibling_subsection_does_not_match() -> None:
    assert not _statute_ok("Cheating is defined in Section 318(1) BNS.", {"BNS:318(4)"})


def test_omitted_sections_are_labelled_not_in_force() -> None:
    from nyaya.ingestion.indiacode import OMITTED_NOTE, ActSpec, parse_act

    spec = ActSpec(code="ITA", title="IT Act", act_id="x")
    rec = {
        "uuid": "u",
        "title": "Omitted",
        "section_number": "66A",
        "order_number": "1",
        "html": "<p>66A. Punishment for sending offensive messages.</p>",
        "handle_uri": "",
    }
    (doc,) = parse_act(spec, [rec])
    assert doc.canonical_id == "ITA:66A"
    assert doc.text.startswith(OMITTED_NOTE)
