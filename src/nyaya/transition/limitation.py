"""Limitation and IBC maintainability calculator (proposal §4 item 6).

Deterministic and data-driven. Every legal constant lives in `IBC_RULES` with a citation so a
legal SME can audit it in one place. None of this is legal advice; outputs carry the
assumptions they rely on.
"""

from __future__ import annotations

from datetime import date, timedelta

from pydantic import BaseModel, ConfigDict, Field


class IBCRules(BaseModel):
    """Every legal constant with its source. SME must verify before v1 (docs/adr/0003)."""

    model_config = ConfigDict(frozen=True)
    # IBC §4 threshold, raised from ₹1 lakh by notification S.O. 1205(E) dated 24 Mar 2020.
    default_threshold_inr: int = 1_00_00_000
    default_threshold_effective_from: date = date(2020, 3, 24)
    default_threshold_before_inr: int = 1_00_000
    # IBC §8(2) / §9(1): file only after 10 days from delivery of the demand notice.
    demand_notice_wait_days: int = 10
    # IBC §10A: no §7/§9/§10 application for defaults arising in this window, ever.
    s10a_start: date = date(2020, 3, 25)
    s10a_end: date = date(2021, 3, 24)
    # IBC §238A + Limitation Act Art. 137: three years from date of default.
    limitation_years: int = 3
    # Supreme Court, In Re: Cognizance for Extension of Limitation (order of 10 Jan 2022):
    # 15.03.2020-28.02.2022 excluded; if limitation would expire in that window, a minimum of
    # 90 days from 01.03.2022 (or the actual balance, if longer).
    covid_start: date = date(2020, 3, 15)
    covid_end: date = date(2022, 2, 28)
    covid_minimum_days_after: int = 90


IBC_RULES = IBCRules()


def add_years(d: date, years: int) -> date:
    try:
        return d.replace(year=d.year + years)
    except ValueError:  # 29 Feb → 28 Feb
        return d.replace(year=d.year + years, day=28)


class LimitationResult(BaseModel):
    right_accrued_on: date
    last_date: date
    covid_extension_applied: bool
    expired_as_of: bool
    as_of: date
    assumptions: list[str] = Field(default_factory=list)


def ibc_limitation(default_date: date, as_of: date) -> LimitationResult:
    """Last date to file a §7/§9 application, counted from the date of default (Art. 137)."""
    r = IBC_RULES
    years, ex_start, ex_end, min_days = (
        r.limitation_years,
        r.covid_start,
        r.covid_end,
        r.covid_minimum_days_after,
    )
    assumptions = [
        "Art. 137 Limitation Act read with IBC §238A: 3 years from date of default.",
        "Day of default excluded (Limitation Act §12(1)).",
        "Does not account for acknowledgments of debt (§18), part payments (§19) or court "
        "holidays on the last day (§4); check these manually.",
    ]
    nominal = add_years(default_date, years)
    restart = ex_end + timedelta(days=1)
    applied = False
    last = nominal
    if default_date < ex_start and nominal >= ex_start:
        # balance remaining on 15.03.2020 runs again from 01.03.2022
        balance = (nominal - ex_start).days
        last = restart + timedelta(days=max(balance, min_days) - 1)
        applied = True
    elif ex_start <= default_date <= ex_end:
        # period begins to run only after the excluded window
        last = add_years(ex_end, years)
        applied = True
    if applied:
        assumptions.append(
            "SC suo motu COVID limitation exclusion (15.03.2020–28.02.2022) applied."
        )
    return LimitationResult(
        right_accrued_on=default_date,
        last_date=last,
        covid_extension_applied=applied,
        expired_as_of=as_of > last,
        as_of=as_of,
        assumptions=assumptions,
    )


class MaintainabilityCheck(BaseModel):
    maintainable: bool
    blockers: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    limitation: LimitationResult | None = None


def ibc_maintainability(
    section: int,
    default_date: date,
    default_amount_inr: int,
    filing_date: date,
    demand_notice_delivered: date | None = None,
) -> MaintainabilityCheck:
    """Threshold, §10A, §8 notice and limitation checks for a §7 or §9 application."""
    if section not in (7, 9):
        raise ValueError("only §7 and §9 applications are supported")
    blockers: list[str] = []
    notes: list[str] = []

    r = IBC_RULES
    threshold = (
        r.default_threshold_inr
        if default_date >= r.default_threshold_effective_from
        else r.default_threshold_before_inr
    )
    if default_amount_inr < threshold:
        blockers.append(
            f"Default ₹{default_amount_inr:,} is below the §4 threshold ₹{threshold:,}."
        )

    if r.s10a_start <= default_date <= r.s10a_end:
        blockers.append(f"Default on {default_date} falls in the §10A window; application barred.")

    if section == 9:
        wait = r.demand_notice_wait_days
        if demand_notice_delivered is None:
            blockers.append(
                "No §8 demand notice recorded; it is mandatory before a §9 application."
            )
        elif filing_date <= demand_notice_delivered + timedelta(days=wait):
            blockers.append(
                f"§9 filed on {filing_date}, before the {wait}-day §8(2) period expired "
                f"(notice delivered {demand_notice_delivered})."
            )
        notes.append("Check for a pre-existing dispute raised in reply to the §8 notice.")

    lim = ibc_limitation(default_date, filing_date)
    if lim.expired_as_of:
        blockers.append(f"Limitation expired on {lim.last_date} (filing on {filing_date}).")

    return MaintainabilityCheck(
        maintainable=not blockers, blockers=blockers, notes=notes, limitation=lim
    )
