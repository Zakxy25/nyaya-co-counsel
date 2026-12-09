# ADR 0001: Quality metrics are computed by code, never by the model

**Status:** accepted · **Date:** 2026-12-08 · **Proposal refs:** §4 items 2–3, §9.8

## Context
The source prompt asked the LLM to self-report `citation_grounding_score` in a YAML block
with no closing fence, mixed with a `[SECTION]` header.

## Decision
- The system prompt forbids self-assessment (`src/nyaya/generation/system_prompt.md`).
- `nyaya.verify.metrics.compute_metrics` derives every field from the verifier, the IRAC
  validator, the PII integrity check and the transition engine.
- The block is emitted as a valid fenced YAML object under `system_quality_metrics:`
  (`render_metrics_block`). Its field list is pinned by a contract test.

## Consequences
Metrics are honest but only as good as the checks behind them. In particular,
`citation_grounding_score` uses a lexical support baseline until the NLI scorer lands in P2;
numbers produced before then must not be reported as entailment results.
