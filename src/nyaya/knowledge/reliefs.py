"""Relief → provision table (seed data, needs SME sign-off): see data/reliefs.yaml."""

from __future__ import annotations

import re
from functools import lru_cache
from importlib import resources

import yaml
from pydantic import BaseModel

from nyaya.knowledge.crosswalk import Crosswalk, load_crosswalk


class ReliefRow(BaseModel):
    relief: str
    patterns: list[str]
    section: str
    verified: bool = False

    def matches(self, text: str) -> bool:
        return any(re.search(p, text, re.I) for p in self.patterns)


class ReliefTable(BaseModel):
    version: str
    rows: list[ReliefRow]

    def check_against(self, crosswalk: Crosswalk) -> None:
        for row in self.rows:
            if crosswalk.forward(row.section) is None:
                raise ValueError(f"{row.relief}: {row.section} has no crosswalk row")
            for p in row.patterns:
                re.compile(p)

    def match(self, brief: str) -> list[ReliefRow]:
        return [r for r in self.rows if r.matches(brief)]


@lru_cache(maxsize=1)
def load_reliefs() -> ReliefTable:
    text = resources.files("nyaya.knowledge.data").joinpath("reliefs.yaml").read_text("utf-8")
    table = ReliefTable.model_validate(yaml.safe_load(text))
    table.check_against(load_crosswalk())
    return table
