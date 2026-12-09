import json

from conftest import POST_2024_BRIEF, PRE_2024_BRIEF, good_answer, responder_from
from nyaya.pipeline import Pipeline, PipelineConfig
from nyaya.retrieval.memory import InMemoryRetriever


def test_post_2024_happy_path(retriever: InMemoryRetriever) -> None:
    res = Pipeline(responder_from(good_answer("BNS")), retriever).run(POST_2024_BRIEF)
    assert res.ok, res.errors
    assert res.metrics and res.metrics.statutory_alignment == "VERIFIED_BNS"
    assert res.metrics.pii_integrity == "PRESERVED"
    assert "## SOURCES" in (res.answer_markdown or "")
    assert res.metrics_block and "system_quality_metrics" in res.metrics_block


def test_pre_2024_requires_crosswalk(retriever: InMemoryRetriever) -> None:
    llm = responder_from(good_answer("IPC"))
    res = Pipeline(llm, retriever).run(PRE_2024_BRIEF, sections_in_issue=["IPC 420", "CrPC 482"])
    assert res.ok, res.errors
    assert res.metrics and res.metrics.statutory_alignment == "VERIFIED_IPC_WITH_CROSSWALK"
    prompt = llm.calls[0][0][1]["content"]
    assert "PRIMARY ACTS: IPC, CrPC, IEA" in prompt and "BNS:318(4)" in prompt


def test_fabricated_citation_is_repaired(retriever: InMemoryRetriever) -> None:
    bad = json.loads(good_answer("BNS"))
    bad["application"] += " See (2019) 5 SCC 123."
    llm = responder_from(json.dumps(bad), good_answer("BNS"))
    res = Pipeline(llm, retriever).run(POST_2024_BRIEF)
    assert res.ok and len(llm.calls) == 2
    assert "failed automated checks" in llm.calls[1][0][-1]["content"]


def test_persistent_failure_fails_closed(retriever: InMemoryRetriever) -> None:
    bad = json.loads(good_answer("BNS"))
    bad["conclusion"] = "{{PERSON_7}} wins."  # invented token
    res = Pipeline(responder_from(json.dumps(bad)), retriever).run(POST_2024_BRIEF)
    assert not res.ok and res.answer_markdown is None
    assert any("invented placeholder" in e for e in res.errors)


def test_invalid_json_then_valid(retriever: InMemoryRetriever) -> None:
    llm = responder_from("not json", good_answer("BNS"))
    assert Pipeline(llm, retriever).run(POST_2024_BRIEF).ok


def test_straddling_dates_route_to_review(retriever: InMemoryRetriever) -> None:
    brief = (
        "The accused committed the offence. FIR registered. Cheating alleged against {{PERSON_1}}."
    )
    res = Pipeline(responder_from(good_answer()), retriever).run(brief)
    assert not res.ok and "advocate review" in res.errors[0]


def test_raw_pii_is_tokenised_before_llm(retriever: InMemoryRetriever) -> None:
    llm = responder_from(good_answer("BNS"))
    Pipeline(llm, retriever).run(POST_2024_BRIEF + " His PAN is ABCPE1234F.")
    assert "ABCPE1234F" not in llm.calls[0][0][1]["content"]


def test_pre_2024_retrieves_new_law_counterparts_without_old_law_sources() -> None:
    """The real corpus has no IPC/CrPC text, so the crosswalk's BNS/BNSS sections must be found."""
    from conftest import FIXTURE_DOCS

    new_law_only = InMemoryRetriever([d for d in FIXTURE_DOCS if "IPC" not in d.acts])
    llm = responder_from(good_answer("IPC"))
    Pipeline(llm, new_law_only).run(PRE_2024_BRIEF, sections_in_issue=["IPC 420", "CrPC 482"])
    prompt = llm.calls[0][0][1]["content"]
    assert "BNS Section 318(4)" in prompt
    assert "BNSS Section 528" in prompt


def test_real_qwen_pre_2024_answer_is_now_refused(retriever: InMemoryRetriever) -> None:
    """Qwen 2.5 7B's answer on 2026-12-09 passed every old check. It cited no source, invented
    a 30-day deadline and analysed a 2023 offence under BNS."""
    qwen = {
        "issues": [
            {
                "question": "Can the High Court under Section 528 BNSS quash the FIR registered "
                "under IPC 420?",
                "tag": "procedural",
            }
        ],
        "rule": "The High Court can quash the FIR under Section 528 BNSS (formerly Section 482 "
        "CrPC). The charge of cheating under IPC 420 (now Section 318(4) BNS) must be "
        "substantiated by evidence of deception.",
        "application": "The High Court must consider whether there is a prima facie case of "
        "cheating under Section 318(4) BNS by {{PERSON_1}} against {{ORGANIZATION_1}}.",
        "conclusion": "The High Court may quash the FIR if there is no prima facie case.",
        "action_items": [
            "File a petition to quash the FIR under Section 528 BNSS (formerly Section 482 CrPC) "
            "in the High Court within 30 days of the FIR registration date."
        ],
    }
    res = Pipeline(responder_from(json.dumps(qwen)), retriever).run(
        PRE_2024_BRIEF, sections_in_issue=["IPC 420", "CrPC 482"]
    )
    assert not res.ok
    joined = " | ".join(res.errors)
    assert "cite no retrieved statute" in joined
    assert "'30 days'" in joined
    assert "IPC governs this matter" in joined


def test_quash_request_brings_in_the_quashing_provision(retriever: InMemoryRetriever) -> None:
    """The post-2024 brief names no section, but asks to quash the FIR: BNSS 528 must be in
    the regime block and the context, so an answer citing it is not refused."""
    llm = responder_from(good_answer("BNS"))
    res = Pipeline(llm, retriever).run(POST_2024_BRIEF)
    assert res.ok, res.errors
    prompt = llm.calls[0][0][1]["content"]
    assert "CrPC:482 → BNSS:528" in prompt
    assert "BNSS Section 528" in prompt.split("<context>")[-1]
    assert any("Quashing" in w and "not yet SME-verified" in w for w in res.warnings)


def test_given_section_is_not_added_twice(retriever: InMemoryRetriever) -> None:
    llm = responder_from(good_answer("IPC"))
    res = Pipeline(llm, retriever).run(PRE_2024_BRIEF, sections_in_issue=["IPC 420", "CrPC 482"])
    assert res.ok, res.errors
    assert not any("Request read as" in w for w in res.warnings)
    assert llm.calls[0][0][1]["content"].count("CrPC:482 → BNSS:528") == 1


UNDATED_BRIEF = (
    "{{PERSON_1}} induced {{PERSON_2}} to pay for a land deal that never existed. "
    "{{PERSON_2}} wants the FIR quashed."
)


def test_strict_mode_sends_undated_brief_to_review(retriever: InMemoryRetriever) -> None:
    res = Pipeline(responder_from(good_answer("BNS")), retriever).run(UNDATED_BRIEF)
    assert not res.ok and res.draft_markdown is None
    assert any("advocate review" in e for e in res.errors)


def test_draft_mode_assumes_current_law_for_undated_brief(retriever: InMemoryRetriever) -> None:
    llm = responder_from(good_answer("BNS"))
    res = Pipeline(llm, retriever, PipelineConfig(strict=False)).run(UNDATED_BRIEF)
    assert res.ok, res.errors
    assert any("assumes the current law" in w for w in res.warnings)
    assert not any("No offence date found" in w or "procedure unclear" in w for w in res.warnings)
    prompt = llm.calls[0][0][1]["content"]
    assert "PRIMARY ACTS: BNS, BNSS, BSA" in prompt and "ASSUMED" in prompt


def test_draft_mode_releases_failed_answer_as_marked_draft(retriever: InMemoryRetriever) -> None:
    bad = json.loads(good_answer("BNS"))
    bad["conclusion"] = "{{PERSON_7}} wins."  # invented token: fails every time
    for strict in (True, False):
        res = Pipeline(
            responder_from(json.dumps(bad)), retriever, PipelineConfig(strict=strict)
        ).run(POST_2024_BRIEF)
        assert not res.ok and res.answer_markdown is None
        assert any("invented placeholder" in e for e in res.errors)
        if strict:
            assert res.draft_markdown is None and not res.vault_mapping
        else:
            assert res.draft_markdown and "{{PERSON_7}} wins." in res.draft_markdown


def test_criminal_search_includes_the_it_act() -> None:
    from nyaya.retrieval.memory import Document

    docs = [
        Document(canonical_id="ITA:66D", kind="S", acts=["ITA"], title="ITA Section 66D",
                 text="cheats by personation by means of any computer resource"),
        Document(canonical_id="BNS:318(4)", kind="S", acts=["BNS"], title="BNS Section 318(4)",
                 text="whoever cheats and dishonestly induces delivery of property"),
    ]  # fmt: skip
    llm = responder_from(good_answer("BNS"))
    Pipeline(llm, InMemoryRetriever(docs)).run(
        POST_2024_BRIEF + " He impersonated a bank officer by means of a computer resource."
    )
    assert "ITA Section 66D" in llm.calls[0][0][1]["content"]
