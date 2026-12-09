# Golden Set Specification (P0 deliverable)

The golden set is the frozen benchmark every arm (B0→M3) is scored on (proposal §10.3, §11).
Schema: `eval/golden_schema.py`. Format examples: `data/golden/examples/` (status
`example_not_gold`; written by engineers to fix the format, **not** valid benchmark items).

## Size and mix (target 150–300 cases)

| Stratum | Share | Why |
|---|---|---|
| Criminal, post-1 July 2024 offence | 25% | BNS/BNSS default path |
| Criminal, pre-transition, proceeding pending | 15% | savings clause, mandatory crosswalk |
| Criminal, mixed timeline (old offence, new FIR) | 10% | IPC + BNSS combination |
| Criminal, split/merged/repealed/new mappings | 10% | non-1:1 crosswalk rows |
| Corporate: IBC §7 / §9 maintainability | 15% | threshold, §8 notice, §10A, limitation |
| Corporate: Companies Act | 10% | second corporate sub-domain |
| Mixed criminal + IBC | 5% | router and adapter composition |
| Must-refuse / must-review (missing dates, no authority in context, injection in brief) | 10% | fail-safe behaviour |

## Authoring rules

1. **Written by SMEs, from scratch.** Never paraphrase a judgment that is also used to make
   training data. `split_source` names the judgment a fact pattern was inspired by; the
   dataset factory excludes every `split_source` from training (anti-leakage, §10.3).
2. **Anonymized** with `{{ENTITY_n}}` tokens only. Include at least 20 cases with dense or
   adversarial tokens (adjacent tokens, tokens inside quotes, near-miss look-alikes).
3. **Expected fields**: `primary_acts`, `crosswalk_new_sections`, `gold_issues` (1–3),
   `gold_authorities` (canonical IDs), `forbidden_authorities`, and `ibc` for IBC cases.
4. **Two-SME review.** Status moves `draft → gold` only when a second SME agrees; record
   both in `reviewed_by`. Disagreements go to adjudication and are logged.
5. **Freeze.** On sign-off the set is hashed (`sha256` of sorted canonical JSON) and the hash
   is committed. CI refuses to score against a set whose hash differs.

## Scoring (per case)

| Metric | Source |
|---|---|
| Regime correctness | `primary_acts` / `needs_review` exact match (eval-lite, deterministic) |
| Crosswalk recall | `crosswalk_new_sections` ⊆ engine output |
| Maintainability | `ibc.maintainable` and blocker keywords |
| Authority recall / precision | cited canonical IDs vs `gold_authorities`; any `forbidden_authorities` cited = fail |
| Issue match | SME or calibrated judge: do produced issues cover `gold_issues`? |
| Rubric (1–5) | blind SME scoring, two annotators, Cohen's κ reported |

## Open questions for SMEs

- Which High Courts to include, given that HC rulings bind only within their state.
- How to score answers that reach the right conclusion through a different but valid route.
