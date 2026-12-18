"""Crosswalk tables (IPC↔BNS, CrPC↔BNSS, IEA↔BSA) loaded as structured, versioned data."""

from __future__ import annotations

import re
from datetime import date
from enum import StrEnum
from functools import lru_cache
from importlib import resources

import yaml
from pydantic import BaseModel, Field

_SECTION_ID = re.compile(r"^(IPC|CrPC|IEA|BNS|BNSS|BSA):[0-9]+[A-Z]*(\([0-9a-z]+\))*$")

OLD_TO_NEW_ACT = {"IPC": "BNS", "CrPC": "BNSS", "IEA": "BSA"}
NEW_TO_OLD_ACT = {v: k for k, v in OLD_TO_NEW_ACT.items()}


class MappingType(StrEnum):
    ONE_TO_ONE = "one_to_one"
    SPLIT = "split"
    MERGED = "merged"
    MODIFIED = "modified"
    REPLACED = "replaced"
    REPEALED = "repealed"
    NEW = "new"


class RowSource(StrEnum):
    OFFICIAL_TABLE = "official_table"  # copied from a published government comparison table
    SEED = "seed"  # hand-written


class CrosswalkRow(BaseModel):
    old: str | None
    new: list[str] = Field(default_factory=list)
    subject: str
    mapping_type: MappingType
    source: RowSource = RowSource.SEED
    corroborated: bool = False  # a second, independent official table pairs the same sections
    note: str = ""  # the source table's summary of what changed
    verified: bool = False  # reviewed by a lawyer (none are)

    @property
    def caution(self) -> str | None:
        """Why this row should not be taken as settled, or None if two official tables agree."""
        label = f"{self.old or '(new)'}→{self.new or '(none)'}"
        if self.source == RowSource.SEED:
            return f"{label}: hand-written crosswalk row, not from an official table."
        if not self.corroborated:
            return f"{label}: from one official table only; the second table does not confirm it."
        return None


class TableSource(BaseModel):
    key: str
    role: str
    publisher: str
    url: str
    sha256: str


class Crosswalk(BaseModel):
    version: str
    transition_date: date
    built_at: date | None = None
    sources: list[TableSource] = Field(default_factory=list)
    rows: list[CrosswalkRow]

    def model_post_init(self, _ctx: object) -> None:
        for row in self.rows:
            for sid in ([row.old] if row.old else []) + row.new:
                if not _SECTION_ID.match(sid):
                    raise ValueError(f"bad section id in crosswalk: {sid!r}")
            if row.mapping_type == MappingType.REPEALED and row.new:
                raise ValueError(f"{row.old}: repealed rows must have no new sections")
            if row.mapping_type == MappingType.NEW and row.old:
                raise ValueError(f"{row.new}: new-offence rows must have no old section")

    def forward(self, old_section: str) -> CrosswalkRow | None:
        """Look up the new-law counterpart(s) of an old-law section id, e.g. 'IPC:420'.

        Falls back sensibly across sub-section levels: 'CrPC:156(3)' uses the 'CrPC:156' row
        when the tables map only the whole section, and 'IPC:376' combines the rows for
        'IPC:376(1)', 'IPC:376(2)', … when the tables map it sub-section by sub-section.
        """
        key = crosswalk_id_or_none(old_section)
        if key is None:
            return None
        exact = next((r for r in self.rows if r.old == key), None)
        if exact:
            return exact
        parts = [r for r in self.rows if r.old and r.old.startswith(key + "(")]
        if parts:
            return _combine(key, parts)
        if "(" in key:
            return self.forward(key[: key.rfind("(")])
        return None

    def backward(self, new_section: str) -> list[CrosswalkRow]:
        """All old-law rows that map into a new-law section id (several for merged sections).

        'BNS:103' also finds rows for 'BNS:103(1)'; 'BNSS:175(3)' finds a 'BNSS:175' row.
        """
        key = crosswalk_id_or_none(new_section)
        if key is None:
            return []
        exact = [r for r in self.rows if key in r.new]
        if exact:
            return exact
        children = [r for r in self.rows if any(n.startswith(key + "(") for n in r.new)]
        if children:
            return children
        if "(" in key:
            return self.backward(key[: key.rfind("(")])
        return []


def crosswalk_id_or_none(raw: str) -> str | None:
    """Canonical id, or None for a section of an Act the crosswalk does not cover (IT Act …)."""
    try:
        return normalise_section_id(raw)
    except ValueError:
        return None


def _combine(key: str, parts: list[CrosswalkRow]) -> CrosswalkRow:
    new = list(dict.fromkeys(n for r in parts for n in r.new))
    types = {r.mapping_type for r in parts}
    if not new:
        mtype = MappingType.REPEALED
    elif len(types) == 1:
        mtype = types.pop()
    elif len({n.split("(")[0] for n in new}) > 1:
        mtype = MappingType.SPLIT
    else:
        mtype = MappingType.MODIFIED
    return CrosswalkRow(
        old=key,
        new=new,
        subject="; ".join(dict.fromkeys(r.subject for r in parts)),
        mapping_type=mtype,
        source=min((r.source for r in parts), key=lambda s: s != RowSource.SEED),
        corroborated=all(r.corroborated for r in parts),
        note=" | ".join(dict.fromkeys(r.note for r in parts if r.note)),
        verified=all(r.verified for r in parts),
    )


def normalise_section_id(raw: str) -> str:
    """'ipc 420' / 'IPC:420' / 'Cr.P.C. 482' → canonical 'IPC:420' / 'CrPC:482'."""
    s = raw.replace(".", "").replace("§", "").strip()
    m = re.match(r"(?i)^(ipc|crpc|iea|bnss|bns|bsa)\s*:?\s*(\S+)$", s)
    if not m:
        raise ValueError(f"cannot parse section id: {raw!r}")
    act = {"ipc": "IPC", "crpc": "CrPC", "iea": "IEA", "bns": "BNS", "bnss": "BNSS", "bsa": "BSA"}[
        m.group(1).lower()
    ]
    head, paren, tail = m.group(2).partition("(")
    return f"{act}:{head.upper()}{paren}{tail.lower()}"


@lru_cache(maxsize=1)
def load_crosswalk() -> Crosswalk:
    text = resources.files("nyaya.knowledge.data").joinpath("crosswalk.yaml").read_text("utf-8")
    return Crosswalk.model_validate(yaml.safe_load(text))
