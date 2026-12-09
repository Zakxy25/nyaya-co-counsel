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


class CrosswalkRow(BaseModel):
    old: str | None
    new: list[str] = Field(default_factory=list)
    subject: str
    mapping_type: MappingType
    verified: bool = False


class Crosswalk(BaseModel):
    version: str
    transition_date: date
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
        """Look up the new-law counterpart(s) of an old-law section id, e.g. 'IPC:420'."""
        key = normalise_section_id(old_section)
        return next((r for r in self.rows if r.old == key), None)

    def backward(self, new_section: str) -> list[CrosswalkRow]:
        """All old-law rows that map into a new-law section id (several for merged sections)."""
        key = normalise_section_id(new_section)
        return [r for r in self.rows if key in r.new]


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
