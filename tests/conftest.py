"""Shared fixtures.

The mini-corpus below is a TEST FIXTURE: short paraphrases written for unit tests, not
official statutory text. The real corpus comes from the ingestion pipeline (P1).
"""

from __future__ import annotations

import json

import pytest

from nyaya.generation.llm import Message, MockLLM
from nyaya.retrieval.memory import Document, InMemoryRetriever

FIXTURE_DOCS = [
    Document(
        canonical_id="BNS:318(4)",
        kind="S",
        acts=["BNS"],
        title="BNS Section 318(4): cheating and dishonestly inducing delivery of property",
        text="Whoever cheats and thereby dishonestly induces the person deceived to deliver "
        "property is punishable with imprisonment which may extend to seven years and fine.",
    ),
    Document(
        canonical_id="BNS:318(1)",
        kind="S",
        acts=["BNS"],
        title="BNS Section 318(1): cheating defined",
        text="Cheating means deceiving a person and fraudulently or dishonestly inducing the "
        "person deceived to deliver property.",
    ),
    Document(
        canonical_id="IPC:420",
        kind="S",
        acts=["IPC"],
        title="IPC Section 420: cheating and dishonestly inducing delivery of property",
        text="Whoever cheats and thereby dishonestly induces the person deceived to deliver "
        "property is punishable with imprisonment up to seven years and fine.",
    ),
    Document(
        canonical_id="BNSS:528",
        kind="S",
        acts=["BNSS"],
        title="BNSS Section 528: saving of inherent powers of High Court",
        text="Nothing in this Sanhita limits the inherent powers of the High Court to prevent "
        "abuse of the process of any court or otherwise to secure the ends of justice.",
    ),
    Document(
        canonical_id="SC:FIXTURE-CIVIL-DISPUTE",
        kind="J",
        acts=["IPC", "BNS"],
        title="Fixture judgment on civil disputes given a criminal colour",
        para=12,
        text="Where the dispute is essentially civil and the complaint shows no dishonest "
        "intention at the inception of the transaction, criminal proceedings for cheating "
        "may be quashed as an abuse of process.",
    ),
]


@pytest.fixture
def retriever() -> InMemoryRetriever:
    return InMemoryRetriever(FIXTURE_DOCS)


POST_2024_BRIEF = (
    "{{PERSON_1}} states that on 15 August 2025 {{PERSON_2}} induced him to transfer ₹12 lakh "
    "for a land deal that never existed. An FIR was registered on 20.08.2025 alleging cheating. "
    "{{PERSON_2}} is the accused and seeks to quash the FIR, claiming it is a civil dispute."
)

PRE_2024_BRIEF = (
    "The offence occurred on 10 March 2023 when {{PERSON_1}} cheated {{ORGANIZATION_1}} of "
    "₹40 lakh. The FIR was registered on 2023-04-02 under IPC 420 and the case was pending "
    "before 1 July 2024. The accused {{PERSON_1}} wants the FIR quashed."
)


def good_answer(regime: str = "BNS") -> str:
    rule = (
        "Cheating and dishonest inducement to deliver property is punishable under Section "
        "318(4) BNS [S1]. The High Court may quash proceedings under Section 528 BNSS."
        if regime == "BNS"
        else "Cheating and dishonest inducement to deliver property was punishable under "
        "Section 420 IPC (now Section 318(4) BNS) [S1]. The High Court may quash under Section 482 "
        "CrPC (now Section 528 BNSS)."
    )
    a, b = (
        ("{{PERSON_1}}", "{{PERSON_2}}")
        if regime == "BNS"
        else ("{{ORGANIZATION_1}}", "{{PERSON_1}}")
    )
    return json.dumps(
        {
            "issues": [
                {
                    "question": "Whether the FIR discloses cheating or a civil dispute",
                    "tag": "substantive",
                }
            ],
            "rule": rule,
            "application": f"{a} and {b} dealt over land. Where the dispute is "
            "civil with no dishonest intention at inception, proceedings may be quashed [J1].",
            "conclusion": f"{b} has an arguable case for quashing.",
            "action_items": ["File a quashing petition before the High Court"],
        }
    )


def responder_from(*answers: str) -> MockLLM:
    queue = list(answers)

    def _r(_m: list[Message], _a: str) -> str:
        return queue.pop(0) if len(queue) > 1 else queue[0]

    return MockLLM(_r)
