"""The generated crosswalk: coverage, provenance and sub-section lookups."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nyaya.ingestion.crosswalk_tables import parse_new_id, parse_old_ids, up_old_refs
from nyaya.knowledge.crosswalk import MappingType, RowSource, load_crosswalk

ACTS = Path("data/corpus/acts.jsonl")


def test_every_row_is_from_an_official_table() -> None:
    cw = load_crosswalk()
    assert len(cw.rows) > 1200
    assert {r.source for r in cw.rows} == {RowSource.OFFICIAL_TABLE}
    assert {s.role for s in cw.sources} == {"primary", "corroboration"}
    assert all(len(s.sha256) == 64 for s in cw.sources)


@pytest.mark.skipif(not ACTS.exists(), reason="acts corpus not present")
def test_every_new_law_section_is_covered_and_exists() -> None:
    cw = load_crosswalk()
    ids = {json.loads(line)["canonical_id"] for line in ACTS.open(encoding="utf-8")}
    bases = {i.split("(")[0] for i in ids}
    referenced = {n for r in cw.rows for n in r.new}
    assert all(n in ids or n in bases for n in referenced)
    for act in ("BNS", "BNSS", "BSA"):
        in_act = {b for b in bases if b.startswith(act + ":")}
        covered = {n.split("(")[0] for n in referenced if n.startswith(act + ":")}
        assert covered == in_act, f"{act}: {sorted(in_act - covered)[:10]}"


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("IPC:302", ["BNS:103(1)"]),
        ("IPC:498A", ["BNS:85", "BNS:86"]),
        ("CrPC:438", ["BNSS:482"]),
        ("CrPC:482", ["BNSS:528"]),
        ("IEA:65B", ["BSA:63"]),
    ],
)
def test_well_known_mappings(old: str, new: list[str]) -> None:
    row = load_crosswalk().forward(old)
    assert row is not None and row.new == new and row.corroborated


def test_subsection_falls_back_to_section() -> None:
    row = load_crosswalk().forward("CrPC:156(3)")
    assert row is not None and row.old == "CrPC:156" and row.new == ["BNSS:175"]


def test_section_combines_its_subsections() -> None:
    row = load_crosswalk().forward("IPC:376")
    assert row is not None and "BNS:64" in row.new and row.old == "IPC:376"


def test_backward_finds_subsection_rows() -> None:
    # 103(1) is old IPC 302; 103(2), murder by a group on grounds of caste etc., is new
    assert sorted(str(r.old) for r in load_crosswalk().backward("BNS:103")) == ["IPC:302", "None"]


def test_omitted_and_new_provisions() -> None:
    cw = load_crosswalk()
    for old in ("IPC:377", "IPC:497", "IPC:124A", "IPC:309"):
        assert cw.forward(old).mapping_type == MappingType.REPEALED  # type: ignore[union-attr]
    assert any(r.old is None and r.new == ["BNS:111"] for r in cw.rows)


@pytest.mark.parametrize(
    ("cell", "want"),
    [
        ("29 and 29A", ["IPC:29", "IPC:29A"]),
        ("230 to 232, 246", ["IPC:230", "IPC:231", "IPC:232", "IPC:246"]),
        ("171-I", ["IPC:171I"]),
        ("228A (1)/(2)", ["IPC:228A(1)", "IPC:228A(2)"]),
        ("376(1) & 376(2)", ["IPC:376(1)", "IPC:376(2)"]),
        ("498A Explanat ion", ["IPC:498A"]),
        ("New", None),
        ("-", None),
    ],
)
def test_parse_old_ids(cell: str, want: list[str] | None) -> None:
    assert parse_old_ids(cell, "IPC") == want


def test_parse_new_id() -> None:
    assert parse_new_id("121 (1)", "BNS") == "BNS:121(1)"
    assert parse_new_id("2(1) (c)", "BSA") == "BSA:2(1)(c)"
    assert parse_new_id("First proviso to section 22", "BSA") == "BSA:22"
    assert parse_new_id("Subject", "BNS") is None


def test_up_old_refs() -> None:
    cell = "231. Counterfeiting coin. 255.Counterfeiting Government stamp. 489A. Counterfeiting"
    assert up_old_refs(cell, "IPC") == ["IPC:231", "IPC:255", "IPC:489A"]
    assert up_old_refs("171-I. Failure to keep election accounts.", "IPC") == ["IPC:171I"]
    assert up_old_refs("357B. Compensation in addition to fine under section 326", "CrPC") == [
        "CrPC:357B"
    ]


def test_other_acts_have_no_mapping_instead_of_crashing() -> None:
    # keyword search can retrieve IT Act 66D for a cheating question; the chat path looks up
    # every retrieved statute in the crosswalk
    cw = load_crosswalk()
    assert cw.backward("ITA:66D") == []
    assert cw.backward("CA2013:447") == []
    assert cw.forward("RERA:18(1)") is None
