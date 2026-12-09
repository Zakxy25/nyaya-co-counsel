"""End-to-end demo of the Nyaya pipeline.

Uses the test suite's mock LLM (canned answers) and fixture corpus, so no model or GPU is needed.
What runs for real: PII gateway, regime decision + crosswalk, citation and IRAC verification,
and the metrics block.

Usage: .venv/bin/python scripts/demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "src")]

from conftest import (  # noqa: E402
    FIXTURE_DOCS,
    POST_2024_BRIEF,
    PRE_2024_BRIEF,
    good_answer,
    responder_from,
)
from nyaya.pipeline import Pipeline  # noqa: E402
from nyaya.retrieval.memory import InMemoryRetriever  # noqa: E402

CASES = [
    ("Post-2024 offence (BNS regime)", POST_2024_BRIEF, None, "BNS"),
    ("Pre-2024 offence (IPC regime + crosswalk)", PRE_2024_BRIEF, ["IPC 420", "CrPC 482"], "IPC"),
]


def main() -> None:
    retriever = InMemoryRetriever(FIXTURE_DOCS)
    for title, brief, sections, regime in CASES:
        print("=" * 78, title, "=" * 78, sep="\n")
        print("BRIEF:", brief, "\n")
        llm = responder_from(good_answer(regime))
        res = Pipeline(llm, retriever).run(brief, sections_in_issue=sections)
        print("OK:", res.ok)
        if res.warnings:
            print("WARNINGS:", res.warnings)
        if res.errors:
            print("ERRORS:", res.errors)
        if res.answer_markdown:
            print("\n" + res.answer_markdown)
        if res.metrics_block:
            print("\n" + res.metrics_block)
        print()


if __name__ == "__main__":
    main()
