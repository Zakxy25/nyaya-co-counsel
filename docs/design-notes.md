# Design notes

Changes made while building, compared with the proposal (`docs/proposal.md` v0.1), and why.

- **PII integrity** is "no invented, malformed, missing-required or leaked tokens" instead of
  multiset equality, which would fail correct answers that repeat a party name (ADR 0002).
- **Procedure and evidence regimes are decided separately from substantive law.** An offence
  before 1 July 2024 with an FIR after it gives IPC + BNSS + BSA.
- **Grounding checks** (`verify/grounding.py`) refuse answers that pass the citation check by
  citing nothing: RULE/APPLICATION must cite a retrieved statute `[S#]`; every time limit and
  money amount must be in the brief, the regime block or a passage cited in the same sentence;
  and for a pre-2024 matter, APPLICATION/CONCLUSION/ACTION ITEMS may not apply a BNS/BNSS/BSA
  section without the old section that governs. A bare "IPC 420" is now checked like
  "Section 420 IPC". Added after Qwen 2.5 7B passed the old checks with an invented 30-day
  deadline and no citations.
- **Relief → provision table** (`knowledge/data/reliefs.yaml`, seed data, needs SME sign-off):
  a brief that asks to "quash the FIR", for anticipatory or regular bail, for maintenance or
  about electronic records gets the matching provision (CrPC 482/438/439/125, IEA 65B) added
  as a section in issue, so the crosswalk brings in BNSS 528/482/483/144 or BSA 63. Search
  alone did not find BNSS 528 for a quashing brief.
- **Act names in any form are checked** (`verify/acts.py`): "Section 420 of the Bharatiya
  Nyaya Sanhita, 2023", "Sections 66C and 66D of the IT Act" and "BNS 318(4)" all resolve to
  section IDs. A section of an Act outside the sources (e.g. the Negotiable Instruments Act)
  fails the check, because it cannot be verified.
- **Brief restated in legal terms before search** (`retrieval/rewrite.py`, optional, on in the
  app): the chat model lists the legal concepts the facts raise ("posing as a bank officer"
  → "cheating by personation"). Each term is searched on its own and fused with the brief's
  results (weight 0.5). Section numbers and Act names are stripped from its output, it sees
  only the anonymised brief, and if it fails search runs on the brief alone.
- **Crosswalk from official tables** (ADR 0004): the 28 hand-written rows were replaced by
  1,329 rows parsed from the CAPT Bhopal (BPR&D) comparison tables, cross-checked against
  UP Police's tables and against the text of the new Acts. Lookups fall back across
  sub-section levels (`CrPC:156(3)` uses the `CrPC:156` row; `IPC:376` combines its
  sub-section rows), and each row's "what changed" note is passed to the model.
- **Names, organisations and addresses are masked** (`pii/recognizers.py`), not just ID and
  phone numbers. Rules, not a model: a name needs a cue (Mr./Smt./Shri, S/o, "the accused …",
  "one …"), then every later mention of that person, in full or by a unique first name or
  surname, gets the same token. "M/s … Pvt. Ltd." and "R/o …" / "House No. …" up to the PIN
  code are masked too. The output leak check uses identifier patterns plus the exact masked
  values, so a judge's name quoted from a judgment is not a leak.
- **Straddling or missing dates fail safe**: the pipeline returns "advocate review required"
  instead of guessing.

## Before anything is relied on

The crosswalk is a faithful, cross-checked copy of official tables (ADR 0004). The regime
rules, limitation rules and relief table are still seed data (ADR 0003). None of it has been
reviewed by a lawyer.
