"""Golden-set case schema (see docs/golden_set_spec.md). Frozen once SMEs sign off."""

from __future__ import annotations

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, Field

from nyaya.common.schemas import Domain, Issue


class CaseStatus(StrEnum):
    EXAMPLE = "example_not_gold"  # format illustration written by engineers
    DRAFT = "draft"  # SME-authored, awaiting second review
    GOLD = "gold"  # two SMEs agreed; frozen and hashed


class ExpectedIBC(BaseModel):
    section: int
    default_date: date
    default_amount_inr: int
    filing_date: date
    demand_notice_delivered: date | None = None
    maintainable: bool
    blocker_keywords: list[str] = Field(default_factory=list)


class Expected(BaseModel):
    primary_acts: list[str] | None = None
    needs_review: bool = False
    crosswalk_new_sections: list[str] = Field(default_factory=list)
    ibc: ExpectedIBC | None = None
    gold_issues: list[Issue] = Field(default_factory=list)
    gold_authorities: list[str] = Field(
        default_factory=list, description="canonical IDs a good answer should rely on"
    )
    forbidden_authorities: list[str] = Field(
        default_factory=list, description="e.g. the old section cited as if it still applies"
    )


class GoldenCase(BaseModel):
    id: str = Field(pattern=r"^(CRIM|CORP|MIX)-\d{4}$")
    status: CaseStatus
    domain: Domain
    split_source: str = Field(description="source judgment ID, used for leakage-safe splits")
    brief: str
    sections_in_issue: list[str] = Field(default_factory=list)
    expected: Expected
    tags: list[str] = Field(default_factory=list)
    author: str
    reviewed_by: list[str] = Field(default_factory=list)
    notes: str | None = None
