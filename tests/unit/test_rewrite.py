"""Query rewriting: cleaning of model terms, Ollama request, pipeline use and failure."""

from __future__ import annotations

import json
from typing import Any

import pytest

from conftest import POST_2024_BRIEF, good_answer, responder_from
from nyaya.pipeline import Pipeline
from nyaya.retrieval.memory import Document, InMemoryRetriever
from nyaya.retrieval.rewrite import OllamaRewriter, clean_terms


def test_numbers_and_act_names_are_stripped() -> None:
    raw = ["Cheating by personation (Section 319 BNS)", "identity theft u/s 66C IT Act",
           "Cheating by personation", "x", "  Criminal   intimidation!  "]  # fmt: skip
    assert clean_terms(raw) == [
        "cheating by personation",
        "identity theft",
        "criminal intimidation",
    ]


class _Resp:
    def __init__(self, body: dict[str, Any]) -> None:
        self.body = json.dumps(body).encode()

    def read(self) -> bytes:
        return self.body

    def __enter__(self) -> _Resp:
        return self

    def __exit__(self, *a: object) -> None:
        return None


def test_ollama_rewriter_sends_only_the_brief_and_requires_terms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    def fake(req: Any, timeout: float) -> _Resp:
        seen["payload"] = json.loads(req.data)
        return _Resp({"message": {"content": '{"terms": ["identity theft", "Section 66C"]}'}})

    monkeypatch.setattr("urllib.request.urlopen", fake)
    assert OllamaRewriter().rewrite("{{PERSON_1}} shared an OTP.") == ["identity theft"]
    p = seen["payload"]
    assert p["format"]["required"] == ["terms"]
    assert "{{PERSON_1}} shared an OTP." in p["messages"][1]["content"]
    assert p["options"]["temperature"] == 0


class FakeRewriter:
    def __init__(self, terms: list[str] | None = None, fail: bool = False) -> None:
        self.terms, self.fail, self.seen = terms or [], fail, ""

    def rewrite(self, brief: str) -> list[str]:
        self.seen = brief
        if self.fail:
            raise OSError("connection refused")
        return self.terms


DOCS = [
    Document(canonical_id="ITA:66D", kind="S", acts=["ITA"], title="ITA Section 66D",
             text="cheats by personation by means of any computer resource"),
    Document(canonical_id="BNS:318(4)", kind="S", acts=["BNS"], title="BNS Section 318(4)",
             text="whoever cheats and dishonestly induces delivery of property"),
    Document(canonical_id="BNSS:528", kind="S", acts=["BNSS"], title="BNSS Section 528",
             text="inherent powers of the High Court"),
]  # fmt: skip


def test_terms_reach_search_and_the_result() -> None:
    rw = FakeRewriter(["personation"])
    llm = responder_from(good_answer("BNS"))
    res = Pipeline(llm, InMemoryRetriever(DOCS), rewriter=rw).run(
        POST_2024_BRIEF + " His PAN is ABCPE1234F."
    )
    assert res.search_terms == ["personation"]
    assert "ABCPE1234F" not in rw.seen  # the rewriter sees the anonymised brief only
    assert "ITA Section 66D" in llm.calls[0][0][1]["content"]


def test_rewriter_failure_falls_back_to_the_brief() -> None:
    res = Pipeline(
        responder_from(good_answer("BNS")),
        InMemoryRetriever(DOCS),
        rewriter=FakeRewriter(fail=True),
    ).run(POST_2024_BRIEF)
    assert res.search_terms == []
    assert any("searched on the brief alone" in w for w in res.warnings)
