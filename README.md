# ⚖️ Nyaya Co-Counsel

**A retrieval-augmented legal research assistant for Indian law that runs entirely on a laptop.**
Describe a case or ask a question; it searches the official text of eight Indian Acts and 2,532
Supreme Court judgments, has a local LLM write a structured IRAC analysis citing only what it
found, and then checks every section and citation in the answer before showing it.

[![ci](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

![Case analysis: a home-buyer brief answered with RERA sections 18(1) and 19(4)](docs/images/case-answer.png)

> **Research project, not legal advice.** No lawyer has reviewed it. The old-law → new-law
> section mappings are copied from official government tables and cross-checked by code; the
> date rules are the author's reading of the Acts; and a 7B model still makes legal mistakes.

---

## Why

India replaced its criminal codes on 1 July 2024 (IPC → BNS, CrPC → BNSS, Evidence Act → BSA),
so a case's facts decide which of two sets of section numbers applies. General chatbots mix them
up and invent section numbers. This project tests how far careful retrieval and deterministic
checks can push a small open model that runs locally, with no client data leaving the machine.

## What it does

| | |
|---|---|
| **Case analysis** | Turns the facts of a matter into ISSUE / RULE / APPLICATION / CONCLUSION / ACTION ITEMS, with every rule cited to a retrieved section `[S1]` or judgment paragraph `[J2]` and linked to India Code or the judgment PDF. |
| **Questions** | Short, sourced answers to questions like *"what is anticipatory bail?"*; greetings are answered instantly without calling the model. |
| **Old law vs new law** | A rule engine reads offence and FIR dates from the brief and decides whether the IPC or the BNS applies (and, separately, CrPC/BNSS and Evidence Act/BSA), then maps sections across with a 1,329-row crosswalk built from official government comparison tables, covering every BNS, BNSS and BSA section. |
| **Answer checks** | Rejects sections that weren't retrieved, Acts that aren't in the sources, time limits and amounts with no source, old-law matters answered under the new law, and law-report citations it can't verify. Failed answers are shown as marked drafts with the failures listed, or withheld in strict mode. |
| **Privacy** | Names, companies, addresses, emails, phone numbers and ID numbers (Aadhaar, PAN, GSTIN, …) are replaced with placeholders before the model sees the text, and restored only in the UI. |

<table>
<tr>
<td><img src="docs/images/question-answer.png" alt="A question answered with sources"></td>
<td><img src="docs/images/welcome.png" alt="Welcome screen"></td>
</tr>
</table>

## How it works

```mermaid
flowchart LR
    A[Message] --> B{Greeting,<br/>question or case?}
    B -- greeting --> R1[Instant reply]
    B -- question --> Q[Hybrid search] --> QA[Short sourced answer] --> V
    B -- case --> P[PII masking] --> F[Fact extraction<br/>+ router] --> L[Old/new law<br/>decision + crosswalk]
    L --> W[Brief restated<br/>in legal terms] --> S[Hybrid search<br/>BM25 + bge-m3, RRF]
    S --> G[Qwen 2.5 7B<br/>IRAC as JSON] --> V[Checks: sections, Acts,<br/>citations, figures, PII]
    V -- fail --> G2[One repair attempt] --> V
    V --> O[Answer, marked draft,<br/>or withheld]
```

**Retrieval (RAG).** 111,679 passages: 5,396 sections and sub-sections of eight Acts, plus
106,283 numbered paragraphs from 2,532 Supreme Court judgments. Each query runs BM25 and dense
search (`bge-m3` embeddings) separately for statutes and judgments, and also runs each legal term
the model extracted from the brief. All the rankings are fused with weighted Reciprocal Rank
Fusion. Exact section IDs go first, and judgments are capped (at most 4 passages, 2 per case) so
they can't crowd out statutes.

| Retrieval on a 24-query dev set | Recall@12 | MRR |
|---|---|---|
| BM25 keyword search | 0.71 | 0.53 |
| **Hybrid (BM25 + bge-m3, RRF)** | **0.83** | **0.72** |

*Statute retrieval over the combined Acts + judgments corpus. Over the Acts alone, hybrid
Recall@10 is 0.92 against 0.71 for BM25. The queries are an engineering dev set, not
lawyer-labelled gold data. Reproduce with `make eval-retrieval`.*

**Generation.** Qwen 2.5 7B runs locally through Ollama with a JSON schema, so the answer always
parses into the IRAC structure. The model is told to cite passages by ID only; law-report
citations it writes itself are stripped.

**Old law → new law.** The crosswalk is generated, not hand-written
(`python -m nyaya.ingestion.crosswalk_tables`, [ADR 0004](docs/adr/0004-crosswalk-from-official-tables.md)).
It is parsed from the section-by-section comparison tables of the Central Academy for Police
Training, Bhopal (BPR&D, Ministry of Home Affairs), and every row is checked two ways: against
Uttar Pradesh Police's independent tables, and against the official text of the new Act.

| Crosswalk | Old sections mapped | Confirmed by both tables | New-Act sections covered |
|---|---|---|---|
| IPC → BNS | 538 | 525 | 358 / 358 |
| CrPC → BNSS | 546 | 546 | 531 / 531 |
| Evidence Act → BSA | 179 | 179 | 170 / 170 |

It also lists 33 new provisions with no old counterpart and 33 omitted old sections (e.g. IPC
124A, 309, 377, 497). Rows only one table supports are flagged in the answer.

**Verification.** Deterministic Python checks, no second model. Answer checks are listed in
[docs/design-notes.md](docs/design-notes.md) with the failure that motivated each one.

## Sources

| Source | Content | Licence |
|---|---|---|
| [India Code](https://www.indiacode.nic.in) (Govt. of India) | Official text of BNS, BNSS, BSA (2023), IT Act 2000, IBC 2016, Companies Act 2013, RERA 2016, Consumer Protection Act 2019 | Government of India legislative text |
| [Indian Supreme Court Judgments](https://registry.opendata.aws/indian-supreme-court-judgments/) (AWS Open Data, Dattam Labs) | 2,532 judgments from 2016–2026 that apply those Acts or the IPC, CrPC and Evidence Act | CC-BY-4.0 |
| CAPT Bhopal (BPR&D, MHA); Uttar Pradesh Police | IPC↔BNS, CrPC↔BNSS, IEA↔BSA comparison tables (URLs and SHA-256 in `crosswalk.yaml`) | Government publications |

The repealed IPC, CrPC and Evidence Act are covered through the crosswalk; India Code no longer
publishes their text. Pre-2023 judgments are OCR scans and can contain recognition errors.

## Run it

Requires Python 3.11+, [Ollama](https://ollama.com) and about 8 GB of free RAM.

```bash
git clone https://github.com/Zakxy25/nyaya-co-counsel.git && cd nyaya-co-counsel
pip install -e ".[dev,ui]"
ollama pull qwen2.5:7b    # ~4.7 GB, writes the answers
ollama pull bge-m3        # ~1.2 GB, embeddings for meaning-based search
make ui                   # http://localhost:8501
```

The Acts corpus (`data/corpus/acts.jsonl`, 4 MB) is in the repo, so the app works straight after
cloning: choose **Official acts only** under Sources. Search falls back to keyword-only until
you embed the Acts (a few minutes):

```bash
python -m nyaya.retrieval.hybrid data/corpus/acts.jsonl
```

The judgments corpus (157 MB) and the full embedding index (237 MB) are too large for git.
Download them from the **Releases** page into `data/corpus/`, or rebuild them:

```bash
python -m nyaya.ingestion.indiacode              # re-download the Acts from India Code
# download the yearly English tars (2016–2026, ~3.4 GB) from
# s3://indian-supreme-court-judgments/data/tar/year=<year>/english/ into data/raw/sc/tar/
python -m nyaya.ingestion.sc_judgments extract   # read the PDFs, keep judgments on these Acts
python -m nyaya.ingestion.sc_judgments build
make index                                       # embed all 111k passages (~2.5 h on a laptop)
```

A case analysis takes 1–2 minutes on an Apple-silicon laptop; questions take 15–40 seconds.

## Tests

```bash
make ci   # ruff, mypy --strict, pytest, eval-lite gates on golden examples
```

Tests run against a mock LLM, so CI needs no model or GPU. They also cover a real Qwen answer
that should be refused, and the old/new-law edge cases.

## Project layout

```
src/nyaya/
  pipeline.py        end-to-end case analysis
  intake.py, chat.py greeting / question / case routing and quick answers
  ingestion/         India Code, Supreme Court and crosswalk-table builders
  retrieval/         BM25, dense index, hybrid RRF fusion, query rewriting
  transition/        old-vs-new-law regime engine, limitation rules
  knowledge/         old→new law crosswalk (generated), relief→provision table
  generation/        prompts and the Ollama client
  verify/            IRAC, citation, Act-name, grounding and metrics checks
  pii/               masking gateway
  analyzer/, router/ fact extraction and domain routing
ui/                  Streamlit app and theme
eval/                retrieval and golden-set evaluation
docs/                proposal, ADRs, design notes
```

## Limitations and next steps

- **No lawyer has reviewed it.** The crosswalk is a cross-checked copy of official tables, but
  the regime rules, limitation rules and relief table are the author's reading of the Acts.
- **The model makes behavioural mistakes** the checks can't catch, such as advice that is wrong
  but cites real sections. The planned fix is **LoRA fine-tuning** of Qwen 2.5 per domain
  (designed in [docs/proposal.md](docs/proposal.md) §10, config in `configs/train/`). This is
  blocked on a verified training set and a 24 GB+ GPU.
- **Supreme Court only**: no High Court judgments yet, and few RERA or consumer cases among the
  judgments.
- **Name detection is rule-based.** Names are found from cues such as Mr./Smt., S/o, "the
  accused …" or "one …"; a name with no cue ("Ramesh went home") is missed, so anonymise
  briefs before pasting real client data.
- **Eight Acts only.** Every section of those Acts is in the corpus, but Indian law has 800+
  central Acts and thousands of state Acts; the rest (Constitution, CPC, Contract Act, NI Act,
  …) are out of scope, and the answer checks reject sections from them.

## Author

Built by [@Zakxy25](https://github.com/Zakxy25).

## Licence

Code: [MIT](LICENSE). Judgment data: CC-BY-4.0, Dattam Labs / AWS Open Data. Statute text: Government of India, via India Code.
