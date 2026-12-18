from datetime import date

import pytest

from nyaya.common.schemas import BriefFacts, DateKind, EventDate
from nyaya.knowledge.crosswalk import MappingType, load_crosswalk, normalise_section_id
from nyaya.transition.engine import Regime, decide_regime, render_regime_block


@pytest.mark.parametrize(
    ("raw", "want"),
    [
        ("ipc 420", "IPC:420"),
        ("Cr.P.C. 482", "CrPC:482"),
        ("IPC:304a", "IPC:304A"),
        ("BNSS 175(3)", "BNSS:175(3)"),
        ("§ BNS 318(4)", "BNS:318(4)"),
    ],
)
def test_normalise(raw: str, want: str) -> None:
    assert normalise_section_id(raw) == want


def test_crosswalk_loads_and_core_rows() -> None:
    cw = load_crosswalk()
    assert cw.transition_date == date(2024, 7, 1)
    assert cw.forward("IPC:420").new == ["BNS:318(4)"]  # type: ignore[union-attr]
    assert cw.forward("CrPC:482").new == ["BNSS:528"]  # type: ignore[union-attr]
    # §4 item 1 of the proposal: BNSS 482 is anticipatory bail, i.e. old CrPC 438
    assert [r.old for r in cw.backward("BNSS:482")] == ["CrPC:438"]
    assert cw.forward("IPC:377").mapping_type == MappingType.REPEALED  # type: ignore[union-attr]


def facts(offence: date | None = None, fir: date | None = None, **kw: object) -> BriefFacts:
    ds = []
    if offence:
        ds.append(EventDate(kind=DateKind.OFFENCE, value=offence, end=kw.pop("end", None)))  # type: ignore[arg-type]
    if fir:
        ds.append(EventDate(kind=DateKind.FIR, value=fir))
    return BriefFacts(dates=ds, **kw)  # type: ignore[arg-type]


def test_post_transition_is_all_new() -> None:
    d = decide_regime(facts(date(2025, 1, 5), date(2025, 1, 6)))
    assert (d.substantive, d.procedure, d.evidence) == (Regime.NEW, Regime.NEW, Regime.NEW)
    assert d.primary_acts == ["BNS", "BNSS", "BSA"]
    assert not d.crosswalk_required


def test_boundary_day_is_new() -> None:
    assert decide_regime(facts(date(2024, 7, 1))).substantive == Regime.NEW


def test_pre_transition_pending_proceeding_is_all_old() -> None:
    d = decide_regime(facts(date(2023, 3, 10), date(2023, 4, 2)), ["IPC 420"])
    assert d.primary_acts == ["IPC", "CrPC", "IEA"]
    assert d.crosswalk_required
    assert d.mapped_sections[0].new == ["BNS:318(4)"]
    # two official tables agree on IPC 420 → BNS 318(4), so no provenance caution
    assert not any("official table" in w for w in d.warnings)


def test_single_source_row_is_flagged() -> None:
    d = decide_regime(facts(date(2023, 3, 10), date(2023, 4, 2)), ["IPC 416"])
    assert any("one official table only" in w for w in d.warnings)


def test_old_offence_new_fir_is_ipc_with_bnss_procedure() -> None:
    d = decide_regime(facts(date(2024, 5, 1), date(2024, 9, 1)))
    assert d.primary_acts == ["IPC", "BNSS", "BSA"]
    assert d.crosswalk_required


def test_straddling_offence_needs_review() -> None:
    d = decide_regime(facts(date(2024, 6, 1), end=date(2024, 8, 1)))
    assert d.needs_review


def test_missing_offence_date_needs_review() -> None:
    assert decide_regime(facts()).needs_review


def test_split_mapping_warns_and_block_renders() -> None:
    d = decide_regime(facts(date(2023, 1, 1), date(2023, 2, 1)), ["IPC 498A"])
    assert any("split mapping" in w for w in d.warnings)
    block = render_regime_block(d)
    assert "PRIMARY ACTS: IPC, CrPC, IEA" in block and "BNS:85, BNS:86" in block


def test_pre_transition_fir_dates_an_undated_offence() -> None:
    # an offence precedes its FIR, so an FIR before 1 July 2024 means IPC even with no offence date
    d = decide_regime(facts(fir=date(2023, 2, 10)))
    assert (d.substantive, d.procedure) == (Regime.OLD, Regime.OLD)
    assert not d.needs_review


def test_post_transition_fir_alone_does_not_date_the_offence() -> None:
    assert decide_regime(facts(fir=date(2024, 9, 1))).substantive == Regime.REVIEW


def test_sections_from_other_acts_warn_instead_of_crashing() -> None:
    d = decide_regime(facts(date(2025, 3, 10)), ["RERA 18", "IT Act 66D", "BNS 318(4)"])
    assert sum("has no old/new-law mapping" in w for w in d.warnings) == 2
    assert any("BNS:318(4)" in r.new for r in d.mapped_sections)
