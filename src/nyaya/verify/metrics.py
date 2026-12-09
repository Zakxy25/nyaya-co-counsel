"""Computed `system_quality_metrics` block (proposal §4 items 2-3, §9.8).

Emitted as a valid fenced YAML object appended by code, never by the model.
"""

from __future__ import annotations

import yaml

from nyaya.common.schemas import GateStatus, StatutoryAlignment, SystemQualityMetrics
from nyaya.pii.gateway import IntegrityReport
from nyaya.transition.engine import Regime, RegimeDecision
from nyaya.verify.citations import VerificationResult


def alignment(decision: RegimeDecision | None, rule_errors: list[str]) -> StatutoryAlignment:
    if decision is None:
        return StatutoryAlignment.NOT_APPLICABLE
    if rule_errors or decision.needs_review:
        return StatutoryAlignment.MISALIGNED
    if decision.substantive == Regime.NEW:
        return StatutoryAlignment.VERIFIED_BNS
    return StatutoryAlignment.VERIFIED_IPC_WITH_CROSSWALK


def compute_metrics(
    *,
    decision: RegimeDecision | None,
    rule_errors: list[str],
    citations: VerificationResult,
    irac_passed: bool,
    pii: IntegrityReport,
    adapter: str,
    base_model: str,
    corpus_snapshot: str,
    request_id: str,
) -> SystemQualityMetrics:
    return SystemQualityMetrics(
        statutory_alignment=alignment(decision, rule_errors),
        citation_grounding_score=round(citations.grounding, 3),
        citation_existence=round(citations.existence, 3),
        irac_compliance=GateStatus.PASSED if irac_passed else GateStatus.FAILED,
        pii_integrity=pii.status,
        adapter=adapter,
        base_model=base_model,
        corpus_snapshot=corpus_snapshot,
        request_id=request_id,
    )


def render_metrics_block(m: SystemQualityMetrics) -> str:
    body = yaml.safe_dump(
        {"system_quality_metrics": m.model_dump(mode="json")}, sort_keys=False, allow_unicode=True
    )
    return f"```yaml\n{body}```"
