"""Supreme Court judgment parsing: both PDF formats, paragraphs, IDs and documents."""

from __future__ import annotations

from nyaya.ingestion.sc_judgments import (
    LICENCE,
    Judgment,
    Paragraph,
    acts_from_list,
    acts_from_mentions,
    canonical_id,
    clean_lines,
    is_boilerplate,
    judgment_documents,
    parse_pdf_text,
    split_paragraphs,
    with_counterparts,
)

LONG = "The appellant was convicted by the trial court and the conviction was upheld."

DIGITAL = f"""[2026] 1 S.C.R. 424
A v. B
Issue for Consideration
Whether the FIR discloses an offence of cheating.
Headnotes†
Code of Criminal Procedure, 1973 – s.482 – quashing – held, the dispute is civil.
Case Law Cited
X v. Y [2019] 2 SCR 1 – relied on.
List of Acts
Code of Criminal Procedure, 1973; Penal Code, 1860.
List of Keywords
Quashing; Cheating.
Case Arising From
CRIMINAL APPELLATE JURISDICTION
Judgment / Order of the Supreme Court
Judgment
J. B. Pardiwala, J.
1. Leave granted.
2. {LONG}
Digital Supreme Court Reports
3. {LONG}
It continues on the next line.
Result of the case: Appeal allowed.
†Headnotes prepared by: Someone
"""

OCR = f"""[2019] 5 S.C.R. 569
STATE OF RAJASTHAN v. X
CRIMINAL APPELLATE JURISDICTION
The Indian Penal Code is discussed. IPC s.302. I.P.C. s.304.
Judgment of the Court was delivered
by
M. R. SHAH, J.
A
1. Leave granted.
2. {LONG}
B
570
3. {LONG}
"""


def test_digital_format_uses_list_of_acts_and_headnote():
    fmt, acts, source, headnote, paras = parse_pdf_text(DIGITAL)
    assert fmt == "digital"
    assert source == "list_of_acts"
    assert acts == ["IPC", "CrPC"]
    assert headnote.startswith("Whether the FIR discloses")
    assert "Case Law Cited" not in headnote
    assert [p.num for p in paras] == [2, 3]  # "Leave granted." is too short to keep
    assert paras[1].text.endswith("on the next line.")
    assert "Result of the case" not in paras[-1].text


def test_ocr_format_drops_margin_letters_and_page_numbers():
    fmt, acts, source, _, paras = parse_pdf_text(OCR)
    assert (fmt, source) == ("ocr", "mentions")
    assert acts == ["IPC"]
    assert [p.num for p in paras] == [2, 3]
    assert all(" B " not in p.text and "570" not in p.text for p in paras)


def test_paragraph_numbers_must_run_in_sequence():
    lines = ["1. " + LONG, "2. " + LONG, "45. of the Act this is a wrapped line", "3. " + LONG]
    paras = split_paragraphs(lines)
    assert [p.num for p in paras] == [1, 2, 3]
    assert "45. of the Act" in paras[1].text


def test_text_before_paragraph_one_is_dropped():
    assert split_paragraphs(["Preamble text that is not numbered.", "7. " + LONG]) == []


def test_running_titles_are_removed():
    lines = clean_lines("\n".join(["A v. B", "1. " + LONG] * 3 + ["Real text."]))
    assert "A v. B" not in lines
    assert lines.count("1. " + LONG) == 3


def test_act_detection():
    assert acts_from_list("Insolvency and Bankruptcy Code, 2016; Companies Act, 2013") == [
        "IBC",
        "CA2013",
    ]
    assert acts_from_mentions("Evidence Act twice. Evidence Act.") == []  # below threshold
    assert with_counterparts(["IPC", "IBC"]) == ["BNS", "IBC", "IPC"]


def _judgment(**kw: object) -> Judgment:
    base: dict[str, object] = dict(
        case_id="2026 INSC 39",
        citation="[2026] 1 S.C.R. 424",
        title="A versus B",
        decision_date="2026-01-05",
        year=2026,
        path="2026_1_424_438",
        acts=["BNS", "IPC"],
        acts_source="list_of_acts",
        format="digital",
        headnote="Held: the dispute is civil.",
        paragraphs=[Paragraph(num=2, text=LONG), Paragraph(num=3, text="x. " * 1500)],
        source_url="https://example/2026_1_424_438_EN.pdf",
        archive_url="https://example/english.tar",
        pdf_sha256="0" * 64,
        extracted_at="2026-12-09T00:00:00+00:00",
    )
    base.update(kw)
    return Judgment.model_validate(base)


def test_canonical_id_prefers_neutral_citation():
    assert canonical_id(_judgment()) == "SC:2026:INSC:39"
    assert canonical_id(_judgment(case_id="")) == "SC:2026-1-S-C-R-424"


def test_documents_label_headnote_and_split_long_paragraphs():
    j = _judgment()
    assert j.licence == LICENCE
    docs = judgment_documents(j)
    assert "SCR headnote (reporter's summary, not the judgment)" in docs[0].title
    assert docs[1].title == "A v. B, [2026] 1 S.C.R. 424, para 2"
    assert docs[1].para == 2
    long_parts = [d for d in docs if d.para == 3]
    assert len(long_parts) > 1
    assert long_parts[0].title.endswith(f"(part 1 of {len(long_parts)})")
    assert all(d.kind == "J" and d.canonical_id == "SC:2026:INSC:39" for d in docs)
    assert all(len(d.text) <= 2500 for d in docs)


def test_procedural_boilerplate_is_dropped_but_quotations_kept():
    assert is_boilerplate("Pending application(s), if any, shall stand disposed of.")
    assert is_boilerplate("We have heard learned counsel for the parties and perused the record.")
    assert not is_boilerplate(
        "Where there is an express legal bar engrafted in any of the provisions of the Code."
    )
    assert not is_boilerplate("Having heard learned counsel, " + LONG * 3)  # long: kept
