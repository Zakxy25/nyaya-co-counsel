from datetime import date

from nyaya.analyzer.extract import analyze, extract_amounts, extract_dates
from nyaya.common.schemas import DateKind, Domain
from nyaya.router.keyword_router import route


def test_dates_typed_by_cue() -> None:
    ds = extract_dates(
        "The offence occurred on 15 August 2025. An FIR was registered on 20.08.2025. "
        "The demand notice was delivered on 2025-02-01."
    )
    assert [(d.kind, d.value) for d in ds] == [
        (DateKind.OFFENCE, date(2025, 8, 15)),
        (DateKind.FIR, date(2025, 8, 20)),
        (DateKind.DEMAND_NOTICE, date(2025, 2, 1)),
    ]


def test_indian_amounts() -> None:
    assert extract_amounts("₹12 lakh, Rs. 1.5 crore and INR 2,50,000") == [
        12_00_000,
        1_50_00_000,
        2_50_000,
    ]


def test_analyze_parties_and_pending() -> None:
    f = analyze("{{PERSON_1}} v {{ORGANIZATION_1}}; the case was pending before 1 July 2024.")
    assert f.parties == ["{{ORGANIZATION_1}}", "{{PERSON_1}}"]
    assert f.proceeding_pending_before_transition is True


def test_router() -> None:
    assert route("FIR for cheating; accused seeks bail under BNSS").domain == Domain.CRIMINAL
    assert route("Operational creditor sent demand notice; file IBC §9 before NCLT").domain == (
        Domain.CORPORATE
    )
    mixed = route(
        "FIR for cheating against directors; accused arrested. Financial creditor "
        "filed CIRP under IBC before NCLT against corporate debtor."
    )
    assert mixed.domain == Domain.MIXED
    assert route("Please advise.").low_confidence


def test_home_buyer_and_consumer_disputes_are_not_routed_as_criminal() -> None:
    from nyaya.router.keyword_router import route

    home = (
        "{{PERSON_1}} booked a flat with a builder in 2019. Possession was promised by December "
        "2022 but the project is incomplete. He wants a refund with interest."
    )
    consumer = (
        "The consumer bought a defective phone; the company alleges no deficiency in service."
    )
    for brief in (home, consumer):
        rd = route(brief)
        assert rd.domain.value == "corporate" and not rd.low_confidence
