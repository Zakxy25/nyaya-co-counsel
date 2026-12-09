# ADR 0002: PII integrity is "no invented, malformed, missing-required or leaked tokens", not multiset equality

**Status:** accepted · **Date:** 2026-12-08 · **Proposal refs:** §3.3, §9.1, §11

## Context
§3.3 defines PII integrity as token multiset equality between input and output. A correct
answer can legitimately repeat a party token many times, or leave out an irrelevant token
(an address, an account number). Multiset equality would fail good answers and push the
model towards padding its output with tokens.

## Decision
The gate (`nyaya.pii.gateway.check_integrity`) fails if the output:
1. contains a token absent from the input (invented or altered);
2. contains a malformed token (`{{person_1}}`, `{{PERSON_1}`, `PERSON_1}}`, …);
3. omits a token the caller marks as required (the pipeline requires every PERSON and
   ORGANIZATION token);
4. contains raw PII found by the Indian recognizers (PAN, Aadhaar with Verhoeff check, GSTIN
   with its check character, IFSC, CIN, DIN, UPI, phone, vehicle registration, email).

## Consequences
Update §3.3's "How measured" column to match. The gate remains a hard gate at 1.00.
