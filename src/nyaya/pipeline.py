"""End-to-end request pipeline (proposal §5.1), with fail-closed gates and one repair pass."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from nyaya.analyzer.extract import analyze
from nyaya.common.schemas import ContextBundle, IRACAnswer, SystemQualityMetrics
from nyaya.generation.llm import LLMClient, Message, build_messages, repair_message
from nyaya.knowledge.crosswalk import crosswalk_id_or_none
from nyaya.knowledge.reliefs import load_reliefs
from nyaya.pii.gateway import IntegrityReport, anonymize, check_integrity, token_inventory
from nyaya.retrieval.memory import Retriever
from nyaya.retrieval.rewrite import QueryRewriter
from nyaya.router.keyword_router import route
from nyaya.transition.engine import (
    RegimeDecision,
    assume_current_law,
    decide_regime,
    render_regime_block,
)
from nyaya.verify.citations import verify_citations
from nyaya.verify.grounding import check_figures, check_old_law_applied, check_sources_cited
from nyaya.verify.irac import check_rule_regime, render_markdown, validate_json, validate_markdown
from nyaya.verify.metrics import compute_metrics, render_metrics_block

CRIMINAL_SPECIAL = ("ITA",)
# A criminal matter can also be a consumer or home-buyer dispute (a builder who cheated
# buyers): then RERA and the Consumer Protection Act are searched too.
CIVIL_SPECIAL = ("RERA", "CPA")
_CIVIL = re.compile(
    r"\bRERA\b|real estate|\bpromoter\b|allottee|home\s*-?buyer|\bbuilder\b|\bflat\b|"
    r"apartment|possession of the|consumer|deficiency in service|unfair trade practice",
    re.I,
)
_MISSING_DATE = re.compile(r"no offence date found|no FIR/proceeding date", re.I)


@dataclass
class PipelineConfig:
    base_model: str = "Qwen2.5-7B-Instruct"
    corpus_snapshot: str = "dev"
    top_k: int = 12  # up to 4 judgment passages + statutes
    max_repairs: int = 1
    # strict: fail closed (no answer unless every check passes; undated briefs go to an
    # advocate). Draft mode (strict=False) assumes the current law for undated briefs and
    # returns an answer that failed checks as `draft_markdown`, with the failures listed.
    strict: bool = True


class PipelineResult(BaseModel):
    request_id: str
    ok: bool
    answer_markdown: str | None = None
    metrics: SystemQualityMetrics | None = None
    metrics_block: str | None = None
    draft_markdown: str | None = None  # draft mode only: an answer that FAILED the checks
    search_terms: list[str] = Field(default_factory=list)  # added by the query rewriter
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    vault_mapping: dict[str, str] = Field(default_factory=dict, exclude=True)


@dataclass
class Pipeline:
    llm: LLMClient
    retriever: Retriever
    config: PipelineConfig = field(default_factory=PipelineConfig)
    # Optional: restates the brief in statutory words before search (retrieval/rewrite.py).
    rewriter: QueryRewriter | None = None

    def run(self, brief: str, sections_in_issue: list[str] | None = None) -> PipelineResult:
        rid = uuid.uuid4().hex[:12]
        warnings: list[str] = []

        # ① PII gateway: defence in depth even though briefs arrive anonymized
        anon = anonymize(brief)
        if anon.detected:
            warnings.append(f"raw PII found and tokenised: {anon.detected}")
        safe_brief = anon.text
        # the parties the user tokenised themselves must survive; names the gateway masked on
        # its own (a witness, a father's name) need not appear in the answer
        required = {t for t in token_inventory(brief) if "PERSON" in t or "ORGANIZATION" in t}

        # ② analyze → ③ route → ④ regime
        facts = analyze(safe_brief)
        rd = route(safe_brief)
        if rd.low_confidence:
            warnings.append("router confidence low: unified adapter used; flag for review")
        decision: RegimeDecision | None = None
        if rd.domain.value in {"criminal", "mixed"}:
            # What the client asks for ("quash the FIR") implies a provision the brief does
            # not name; it joins the sections in issue so the crosswalk maps it.
            given = {crosswalk_id_or_none(x) for x in sections_in_issue or []}
            implied = [r for r in load_reliefs().match(safe_brief) if r.section not in given]
            for r in implied:
                note = "" if r.verified else " (relief table row not yet SME-verified)"
                warnings.append(f"Request read as '{r.relief}': {r.section} added{note}.")
            decision = decide_regime(
                facts, [*(sections_in_issue or []), *(r.section for r in implied)]
            )
            warnings += decision.warnings
            if decision.needs_review and not self.config.strict:
                decision = assume_current_law(decision)
                # the "no date found" warnings are replaced by the one below
                warnings = [w for w in warnings if not _MISSING_DATE.search(w)]
                warnings.append(
                    "Draft mode: the brief gives no usable offence/FIR date, so this answer "
                    "assumes the current law (BNS/BNSS/BSA). Add the dates for an exact answer."
                )
            if decision.needs_review:
                return PipelineResult(
                    request_id=rid,
                    ok=False,
                    warnings=warnings,
                    errors=["regime cannot be decided automatically; advocate review required"],
                )
        regime_block = (
            render_regime_block(decision) if decision else "<regime_decision>N/A</regime_decision>"
        )

        # ⑤ retrieve
        # The crosswalk's new-law sections join the query (exact-match boost) and their Acts
        # join the filter, so a pre-2024 matter still retrieves the BNS/BNSS/BSA counterparts.
        mapped_new = [n for row in decision.mapped_sections for n in row.new] if decision else []
        terms: list[str] = []
        if self.rewriter is not None:
            try:
                terms = self.rewriter.rewrite(safe_brief)
            except (OSError, ValueError, KeyError) as e:
                warnings.append(f"Rewriting the brief into legal terms failed ({e}); searched on "
                                "the brief alone.")  # fmt: skip
        query = " ".join([safe_brief, *(sections_in_issue or []), *mapped_new])
        acts: list[str] | None = None
        if decision:
            # The IT Act is a special criminal law that applies alongside BNS/BNSS/BSA under
            # either regime (cyber fraud, identity theft, privacy, obscene content online).
            civil = CIVIL_SPECIAL if _CIVIL.search(safe_brief) else ()
            acts = sorted(
                {
                    *decision.primary_acts,
                    *(n.split(":")[0] for n in mapped_new),
                    *CRIMINAL_SPECIAL,
                    *civil,
                }
            )
        ctx = self.retriever.retrieve(query, k=self.config.top_k, acts=acts, also=terms or None)

        # ⑥ generate (+ ⑦/⑧ verify, one repair pass)
        messages: list[Message] = build_messages(safe_brief, regime_block, ctx)
        allowed: set[str] = set()
        if decision:
            for row in decision.mapped_sections:
                allowed |= {*row.new, *([row.old] if row.old else [])}

        errors: list[str] = []
        draft: str | None = None
        for attempt in range(self.config.max_repairs + 1):
            raw = self.llm.generate(messages, rd.adapter)
            ans, irac_json = validate_json(raw)
            errors = list(irac_json.errors)
            if ans is None:
                messages = [
                    *messages,
                    {"role": "assistant", "content": raw},
                    repair_message(errors),
                ]
                continue
            md = render_markdown(ans)
            irac_md = validate_markdown(md)
            cites = verify_citations(md, ctx, allowed_sections=allowed)
            rule_errs = check_rule_regime(md, decision) if decision else []
            rule_errs += check_old_law_applied(md, decision) if decision else []
            grounding = check_sources_cited(md, ctx) + check_figures(
                md, ctx, safe_brief, regime_block
            )
            pii = check_integrity(safe_brief, md, required=required, vault=anon.mapping)
            errors = irac_md.errors + cites.hard_failures + rule_errs + grounding + _pii_errors(pii)
            draft = resolve_ids(cites.cleaned_text, ctx)
            if not errors:
                metrics = compute_metrics(
                    decision=decision,
                    rule_errors=rule_errs,
                    citations=cites,
                    irac_passed=irac_md.passed,
                    pii=pii,
                    adapter=rd.adapter,
                    base_model=self.config.base_model,
                    corpus_snapshot=self.config.corpus_snapshot,
                    request_id=rid,
                )
                weak = [f.span for f in cites.findings if f.resolved and not f.grounded]
                if weak:
                    warnings.append(f"weakly supported citations: {weak}")
                return PipelineResult(
                    request_id=rid,
                    ok=True,
                    search_terms=terms,
                    answer_markdown=resolve_ids(cites.cleaned_text, ctx),
                    metrics=metrics,
                    metrics_block=render_metrics_block(metrics),
                    warnings=warnings,
                    vault_mapping=anon.mapping,
                )
            if attempt < self.config.max_repairs:
                messages = [
                    *messages,
                    {"role": "assistant", "content": raw},
                    repair_message(errors),
                ]

        # fail closed (strict) or release the last answer as a marked draft
        return PipelineResult(
            request_id=rid,
            ok=False,
            draft_markdown=None if self.config.strict else draft,
            search_terms=terms,
            errors=errors,
            warnings=warnings,
            vault_mapping={} if self.config.strict else anon.mapping,
        )


def _pii_errors(r: IntegrityReport) -> list[str]:
    out = []
    if r.invented_tokens:
        out.append(f"invented placeholder tokens: {r.invented_tokens}")
    if r.malformed_tokens:
        out.append(f"malformed placeholder tokens: {r.malformed_tokens}")
    if r.missing_required:
        out.append(f"party tokens missing from answer: {r.missing_required}")
    if r.raw_pii_leaks:
        out.append(f"raw PII in output: {r.raw_pii_leaks}")
    return out


def resolve_ids(text: str, ctx: ContextBundle) -> str:
    """Append a sources panel mapping [S#]/[J#] to canonical IDs and URLs."""
    used = [p for p in ctx.passages if f"[{p.ref_id}]" in text]
    if not used:
        return text
    lines = [
        f"- [{p.ref_id}] {p.title} — `{p.canonical_id}`"
        + (f" ({p.source_url})" if p.source_url else "")
        for p in used
    ]
    return text + "\n\n## SOURCES\n" + "\n".join(lines)


__all__ = ["IRACAnswer", "Pipeline", "PipelineConfig", "PipelineResult"]
