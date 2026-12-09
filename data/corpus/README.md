# Corpus

| File | What it is | Built by |
|---|---|---|
| `acts.jsonl` | **Official text** of BNS, BNSS, BSA (2023), IT Act (2000), IBC (2016), Companies Act (2013), RERA (2016) and Consumer Protection Act (2019), one document per section or sub-section (e.g. `BNS:318(4)`) | `python -m nyaya.ingestion.indiacode` |
| `sc_judgments.jsonl` | **Supreme Court judgments** 2016–2026 that deal with our Acts: one document per numbered paragraph (e.g. `SC:2024:INSC:198`, para 26) plus one labelled SCR headnote per judgment | `python -m nyaya.ingestion.sc_judgments extract` then `build` |
| `embeddings.bge-m3.npz` | `bge-m3` vectors for every passage above, keyed by a hash of title + text | `make index` |
| `dev_seed.jsonl` | The 5-document **test fixture** from `tests/conftest.py`: paraphrases, not official text | exported from the tests |

One JSON object per line, matching `nyaya.retrieval.memory.Document`.

## acts.jsonl

- **Source:** India Code (indiacode.gov.in), the official central repository named in the
  proposal (§9.0), via its public DSpace search API. Raw records with provenance (source URL,
  fetch time, SHA-256) are in `data/raw/indiacode/`. Rebuild without re-fetching:
  `python -m nyaya.ingestion.indiacode --offline`.
- **Not included:** the repealed IPC, CrPC and Indian Evidence Act. India Code no longer
  publishes their central section texts, and the other sources named in the proposal (MHA,
  IBBI, NCLT) do not either. Old-law sections are covered only by the crosswalk.
- **Known gaps:** Companies Act sub-sections omitted by amendments (e.g. 2(49), 132(6)–(9),
  342(2)–(4)) are absent in the source. Companies Act 2(91) is merged into 2(90) because of a
  formatting quirk in the source. Amendment footnote markers such as `1[` are kept in the text.
- **Omitted sections** (e.g. IT Act 66A, struck down in *Shreya Singhal* (2015); Companies Act
  93) keep their former wording on India Code. Their text here starts with a "NOT IN FORCE"
  note so the model does not treat them as law in force.
- India Code text is kept as published. It has not been checked by a legal expert.

## sc_judgments.jsonl

- **Source:** "Indian Supreme Court Judgments" on the Registry of Open Data on AWS (Dattam
  Labs), a bulk mirror of the Court's digital Supreme Court Reports. Licence **CC-BY-4.0**.
  Attribution: Indian Supreme Court Judgments, Dattam Labs, Registry of Open Data on AWS
  (https://registry.opendata.aws/indian-supreme-court-judgments/), CC-BY-4.0. The Court's own
  portals (sci.gov.in, scr.sci.gov.in) put search behind a CAPTCHA, so the mirror was used
  instead (decided with the project owner; proposal §19.2).
- **Selection:** of all English judgments 2016–2026, those whose "List of Acts" (digital
  reports) or text (≥ 3 mentions, older OCR reports) names IPC, CrPC, the Evidence Act, BNS,
  BNSS, BSA, the IBC or the Companies Act 2013: **2,532 judgments, 106,283 passages**
  (2016: 143, 2017: 172, 2018: 183, 2019: 282, 2020: 145, 2021: 239, 2022: 280, 2023: 288,
  2024: 313, 2025: 390, 2026: 97). Judgments on an old Act are also tagged with the new
  counterpart (IPC → BNS, CrPC → BNSS, Evidence Act → BSA), so a precedent on IPC 420 is found
  for a BNS 318 matter.
- **Provenance:** every kept judgment, with its paragraphs, the S3 URL of its PDF and the
  PDF's SHA-256, is in `data/raw/sc/judgments/<year>.jsonl`. Metadata parquet files are in
  `data/raw/sc/metadata/`. The 3.35 GB yearly tar archives were deleted after extraction;
  re-download them from `s3://indian-supreme-court-judgments/data/tar/year=<year>/english/`
  to re-run `extract`.
- **Two formats:** 2024 onwards (and part of 2023) are born-digital reports with an "Issue
  for Consideration", headnotes and a "List of Acts". Earlier years are OCR scans of the
  printed reports: expect recognition errors and footnote digits glued to words
  ("Madras1"). Paragraphs that cannot be found in sequence are dropped, as is any paragraph
  under 40 characters (e.g. "1. Leave granted.") and short procedural lines ("Pending
  applications, if any, stand disposed of.").
- **Headnotes** are the reporter's editorial summary, not the Court's words. Their passages
  are titled "SCR headnote (reporter's summary, not the judgment)".
- **Not checked against the Court's portal.** The CAPTCHA blocks automated comparison; a
  person should spot-check the sample in `SPOT_CHECK.md` against sci.gov.in before anything
  is relied on.
- **Selection by mentions is loose for OCR years:** a judgment that mentions the Evidence
  Act three times is kept even if it is mainly about another statute (e.g. a motor-accident
  claim).
- **In search**, at most 4 judgment passages (at most 2 from one case) go into a 12-passage
  bundle; statutes always come first.
