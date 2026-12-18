"""Chat answers: grounded in retrieved passages, PII-masked, unverified sections flagged."""

from __future__ import annotations

from nyaya.chat import answer
from nyaya.common.schemas import ContextBundle, ContextPassage
from nyaya.generation.llm import Message


class FakeChat:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.seen: list[Message] = []

    def chat(self, messages: list[Message], max_tokens: int = 500) -> str:
        self.seen = messages
        return self.reply


class FakeRetriever:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def retrieve(self, query, k=8, acts=None, also=None):  # type: ignore[no-untyped-def]
        self.queries.append(query)
        return ContextBundle(
            passages=[
                ContextPassage(
                    ref_id="S1",
                    canonical_id="BNS:318(4)",
                    title="BNS Section 318(4)",
                    text="Whoever cheats and thereby dishonestly induces the person deceived...",
                )
            ]
        )


def test_legal_question_is_grounded_and_cited() -> None:
    llm = FakeChat("Cheating is punished under Section 318(4) BNS [S1].")
    ret = FakeRetriever()
    out = answer("what is the punishment for cheating?", llm, ret)
    assert ret.queries and "<context>" in llm.seen[-1]["content"]
    assert "318(4)" in out.markdown and not out.cautions


def test_section_not_in_sources_is_flagged() -> None:
    llm = FakeChat("Cheating is under Section 302 IPC and Section 318(4) BNS [S1].")
    out = answer("what is cheating?", llm, FakeRetriever())
    assert any("302" in c for c in out.cautions)


def test_small_talk_skips_retrieval() -> None:
    ret = FakeRetriever()
    out = answer("write me a poem", FakeChat("I can help with Indian law questions."), ret)
    assert not ret.queries and "Indian law" in out.markdown


def test_pii_is_masked_before_the_model_sees_it() -> None:
    llm = FakeChat("Noted.")
    answer("my phone is 9876543210, what is bail?", llm, FakeRetriever())
    assert "9876543210" not in llm.seen[-1]["content"]


def test_old_law_name_of_a_retrieved_section_is_accepted() -> None:
    class BailRetriever(FakeRetriever):
        def retrieve(self, query, k=8, acts=None, also=None):  # type: ignore[no-untyped-def]
            return ContextBundle(
                passages=[
                    ContextPassage(
                        ref_id="S1",
                        canonical_id="BNSS:483(1)",
                        title="BNSS Section 483(1)",
                        text="A High Court or Court of Session may direct that any person "
                        "accused of an offence and in custody be released on bail.",
                    )
                ]
            )

    llm = FakeChat("Regular bail is under Section 483 BNSS [S1], formerly Section 439 CrPC.")
    out = answer("what is regular bail?", llm, BailRetriever())
    assert not out.cautions


def test_chat_counterparts_ignore_acts_outside_the_crosswalk() -> None:
    from nyaya.chat import old_law_counterparts
    from nyaya.knowledge.crosswalk import load_crosswalk
    from nyaya.retrieval.memory import Document, InMemoryRetriever

    docs = [
        Document(
            canonical_id="ITA:66D",
            title="IT Act Section 66D",
            text="cheating by personation using computer resource",
            kind="S",
            acts=["ITA"],
        ),
        Document(
            canonical_id="BNS:318(4)",
            title="BNS Section 318(4)",
            text="cheating and dishonestly inducing delivery of property",
            kind="S",
            acts=["BNS"],
        ),
    ]
    ctx = InMemoryRetriever(docs).retrieve("cheating", k=5)
    assert "IPC:420" in old_law_counterparts(ctx, load_crosswalk())
