# ADR 0003: Every legal rule in code is seed data until an SME signs it off

**Status:** accepted · **Date:** 2026-12-08 · **Proposal refs:** §9.4, §18

## Context
The deterministic engines encode legal rules. If a rule is wrong, the system will be wrong
consistently and confidently, which is worse than a model error.

## Decision
Legal content lives in data, each item names its source, and nothing is marked verified by
engineers:

| Item | Location | Source to verify against |
|---|---|---|
| Crosswalk rows: now generated from two official tables and cross-checked (ADR 0004); `verified: false` until a lawyer reviews them | `src/nyaya/knowledge/data/crosswalk.yaml` | CAPT Bhopal and UP Police comparison tables; gazetted BNS/BNSS/BSA |
| Substantive law follows offence date | `transition/engine.py` | Art. 20(1) Constitution; general principles |
| Pending proceedings continue under CrPC | `transition/engine.py` | BNSS §531(2)(a) |
| Evidence follows procedural position | `transition/engine.py` | BSA repeal-and-savings provision (§170) — **confirm** |
| IBC threshold ₹1 crore from 24 Mar 2020 | `transition/limitation.py` (`IBCRules`) | S.O. 1205(E) |
| §8(2) 10-day wait before §9 | `IBCRules` | IBC §8(2), §9(1) |
| §10A window 25 Mar 2020–24 Mar 2021 | `IBCRules` | IBC §10A and its extensions |
| 3-year limitation from default | `IBCRules` | IBC §238A; Limitation Act Art. 137 |
| COVID exclusion 15 Mar 2020–28 Feb 2022, 90-day minimum | `IBCRules` | SC suo motu order dated 10 Jan 2022 |

Crosswalk rows that only one official table supports add a warning to every answer that uses
them (ADR 0004). A lawyer can still set `verified: true` row by row in a reviewed pull request.

## Known gaps (not modelled yet)
Continuing offences (routed to review), acknowledgment of debt (Limitation Act §18), part
payment (§19), court-holiday extension (§4), and real-estate allottee thresholds under §7.
