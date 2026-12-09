"""Relief → provision table: patterns, crosswalk links, seed status."""

from __future__ import annotations

import pytest

from nyaya.knowledge.crosswalk import load_crosswalk
from nyaya.knowledge.reliefs import ReliefRow, ReliefTable, load_reliefs


@pytest.mark.parametrize(
    ("brief", "sections"),
    [
        ("The accused seeks to quash the FIR.", ["CrPC:482"]),
        ("A petition for quashing of the proceedings is pending.", ["CrPC:482"]),
        ("He apprehends arrest and wants anticipatory bail.", ["CrPC:438"]),
        ("The accused, in custody, seeks bail.", ["CrPC:439"]),
        ("The wife claims maintenance for herself and the child.", ["CrPC:125"]),
        ("The CCTV footage was produced without a certificate.", ["IEA:65B"]),
        ("The question is the maintainability of the petition.", []),
    ],
)
def test_requests_map_to_provisions(brief: str, sections: list[str]) -> None:
    assert [r.section for r in load_reliefs().match(brief)] == sections


def test_every_row_has_a_crosswalk_row_and_is_marked_unverified() -> None:
    table = load_reliefs()
    cw = load_crosswalk()
    assert all(cw.forward(r.section) for r in table.rows)
    assert not any(r.verified for r in table.rows)  # flip only after SME sign-off


def test_a_row_without_a_crosswalk_row_is_rejected() -> None:
    bad = ReliefTable(version="x", rows=[ReliefRow(relief="x", patterns=["x"], section="CrPC:999")])
    with pytest.raises(ValueError, match="no crosswalk row"):
        bad.check_against(load_crosswalk())
