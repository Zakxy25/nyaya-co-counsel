# ADR 0004: The crosswalk is copied from official tables and cross-checked, not hand-written

**Status:** accepted · **Date:** 2026-12-18 · **Supersedes:** the crosswalk row of ADR 0003

## Context
The crosswalk started as 28 hand-written rows. A brief that cited any other IPC, CrPC or
Evidence Act section got no new-law counterpart, and the rows rested on the author's reading
of the Acts. No lawyer is available to review ~1,300 rows.

## Decision
Generate the crosswalk from published government comparison tables and check it
mechanically (`python -m nyaya.ingestion.crosswalk_tables`):

1. **Primary source:** the section-by-section comparison summaries (BNS↔IPC, BNSS↔CrPC,
   BSA↔IEA) by the Central Academy for Police Training, Bhopal (BPR&D, Ministry of Home
   Affairs). Each row gives the new section, subject, old section(s) and what changed.
2. **Independent second source:** Uttar Pradesh Police's corresponding-section tables for the
   same three pairs. A row is `corroborated: true` only if this table pairs the same new and
   old section numbers.
3. **Against the Acts:** every new-law section a row points to must exist in the official
   BNS/BNSS/BSA text in `acts.jsonl`; otherwise the row is dropped and reported.
4. **Provenance:** source URLs and SHA-256 of the PDFs are written into the YAML; the PDFs are
   kept in `data/raw/crosswalk/`.

Result (built 2026-12-18): 1,329 rows; every one of the 358 BNS, 531 BNSS and 170 BSA sections
is covered; 1,263 old sections are mapped, of which 1,250 are confirmed by both tables;
33 new provisions and 33 omitted old sections; no row dropped.

## Consequences
- The engine warns only when a row is from one table alone (13 BNS rows where the tables
  disagree, and omitted sections that only the UP table lists). A row both tables agree on is
  used without a caution.
- The official position is kept even where commentary differs: IPC 124A (sedition) is
  **omitted** and BNS 152 is a **new** offence, as both tables record.
- `verified` still means "reviewed by a lawyer" and stays `false`. Agreement between two
  official tables is strong evidence, not a legal opinion.
- Regenerating is deterministic from the saved PDFs (`--offline`), so a corrected table from
  either publisher can be adopted by re-running the build and reviewing the diff.
