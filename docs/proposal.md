# Nyaya Co-Counsel — Design Proposal
### A Domain-Specialized Legal AI for Indian Criminal & Corporate Practice
**Qwen 2.5 foundation model + LoRA adapter layers + grounded retrieval**

| Field | Value |
|---|---|
| Document type | Project proposal and high-level design (HLD) |
| Source brief | `ai-project-prompt.md` (same folder) |
| Status | Draft v0.1, for review |
| Date | 2026-09-27 |
| Scope | Academic project, built to production standards for quality, reliability and traceability |

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Why This System Is Needed, What Makes It Different, and the Challenges](#2-why-this-system-is-needed-what-makes-it-different-and-the-challenges)
3. [Goals, Non-Goals and Success Criteria](#3-goals-non-goals-and-success-criteria)
4. [Review of the Source Prompt](#4-review-of-the-source-prompt)
5. [High-Level Architecture](#5-high-level-architecture)
6. [LoRA Primer, Applied to Qwen 2.5](#6-lora-primer-applied-to-qwen-25)
7. [Candidate Designs (Visual Catalogue)](#7-candidate-designs-visual-catalogue)
8. [Recommended Design and Rationale](#8-recommended-design-and-rationale)
9. [Core Components: Approach](#9-core-components-approach)
10. [LoRA Training Program](#10-lora-training-program)
11. [Evaluation Framework](#11-evaluation-framework)
12. [Reliability, MLOps and Observability](#12-reliability-mlops-and-observability)
13. [Security, Privacy and Responsible AI](#13-security-privacy-and-responsible-ai)
14. [Technology Stack](#14-technology-stack)
15. [Compute Plan and Budget](#15-compute-plan-and-budget)
16. [Repository Layout](#16-repository-layout)
17. [Delivery Roadmap](#17-delivery-roadmap)
18. [Risks and Mitigations](#18-risks-and-mitigations)
19. [Open Decisions](#19-open-decisions)
20. [Appendix: Glossary](#20-appendix-glossary)

---

## 1. Executive Summary

We will build **Nyaya Co-Counsel**, an internal AI assistant for an Indian law firm. It reads an **anonymized client brief** and returns **IRAC-structured legal analysis** (Issue, Rule, Application, Conclusion). Every statutory citation and precedent in the output must trace back to an official source.

Four ideas shape the design:

1. **LoRA teaches behaviour. Retrieval supplies facts.** LoRA adapters on **Qwen 2.5** teach the model the *skills*: legal reasoning style, IRAC discipline, BNS/BNSS/BSA vocabulary, IPC→BNS cross-walk habits, placeholder preservation, and declining to invent citations. A **retrieval layer (RAG)** over the official corpus supplies the *facts*: section text and judgments. We do not rely on the adapter weights to memorise case law.
2. **One adapter per domain, chosen at request time.** A shared base model serves a **Criminal adapter** and a **Corporate/Insolvency adapter** through multi-LoRA serving. A lightweight router picks the adapter for each request, or both for mixed briefs.
3. **Deterministic checks around the model.** A date-aware *Statutory Transition Engine*, a *Citation Verifier*, an *IRAC schema validator* and a *PII-token integrity checker* are ordinary code, not model outputs. The `[SYSTEM_QUALITY_METRICS]` block is **computed by the pipeline**, not self-reported by the LLM.
4. **Engineered like a product.** Versioned data and adapters, evaluation gates in CI, canary rollout, audit logs, and reproducible training runs.

---

## 2. Why This System Is Needed, What Makes It Different, and the Challenges

### 2.1 Why it is needed

**1. India changed its entire criminal-law foundation overnight.**
On **1 July 2024**, the Bharatiya Nyaya Sanhita, Bharatiya Nagarik Suraksha Sanhita and Bharatiya Sakshya Adhiniyam replaced the IPC (1860), the CrPC (1973) and the Indian Evidence Act (1872). For more than 150 years, advocates, judges and the precedents they rely on used IPC/CrPC section numbers. Almost every section number has now changed, some provisions were split or merged, and some offences are new. The courts will run **two regimes in parallel for years**:

```
   Offence / cause of action date
   ──────────────────────────────────────────┬─────────────────────────────────────────►
            before 1 July 2024               │           on / after 1 July 2024
   ─────────────────────────────────────────  │  ──────────────────────────────────────
   Charges under IPC / CrPC / IEA            │  Charges under BNS / BNSS / BSA
   Precedents cite IPC numbers    ◄──────────┼──────────►  Same precedents must be READ
   Pending trials continue (BNSS §531)       │             against NEW section numbers
                                             │
                     ▲ every brief must first answer: "which regime applies?"
```

Each brief therefore needs extra steps: work out the regime, map old sections to new ones, and check that the precedents still line up. These steps are repetitive and easy to get wrong, and an error can cost the client dearly.

**2. Corporate and insolvency practice is deadline- and threshold-driven.**
IBC proceedings have strict timelines (for example, statutory limits on the CIRP period), default thresholds for filing §7 and §9 applications, a mandatory §8 demand-notice step for operational creditors, and limitation rules drawn from the Limitation Act, 1963. A missed threshold or limitation point can make a petition non-maintainable before the NCLT even reaches the merits.

**3. Research time is the bottleneck, especially for small and mid-sized firms.**
Before an advocate can advise, juniors spend hours pulling statutes, finding binding precedent and structuring the analysis. Premium legal databases are expensive and return *search results*, not *structured analysis*. The Indian court system also carries a very large pending caseload (tracked on the National Judicial Data Grid), so time saved on first-draft analysis matters.

**4. General-purpose AI chatbots are unsafe for this job.**

| Failure of generic LLMs | Why it matters in legal practice |
|---|---|
| **Fabricated citations** with plausible-looking case names, volumes and pages | Courts in several jurisdictions have sanctioned lawyers for filing AI-invented authorities (for example *Mata v. Avianca*, S.D.N.Y. 2023). Reputational and disciplinary risk. |
| **Pre-2024 training bias**: they default to IPC/CrPC | Wrong statute cited for a 2025 offence. The advice is defective on its face. |
| **No provenance**: an answer cannot be traced to a source | An advocate cannot rely on, or defend, an untraceable claim. |
| **Unstructured prose** | Not usable as a first draft for a legal memo or opinion. |
| **Client data sent to third-party clouds** | Conflicts with client confidentiality and privilege, and with the Digital Personal Data Protection Act, 2023. |

### 2.2 What makes this system different

```
        GENERIC CHATBOT                     LEGAL SEARCH DATABASE               NYAYA CO-COUNSEL
   ┌─────────────────────────┐        ┌─────────────────────────┐        ┌─────────────────────────────┐
   │ fluent answer           │        │ accurate documents      │        │ fluent  +  accurate         │
   │ ✗ may invent citations  │        │ ✗ no analysis           │        │ ✓ IRAC analysis             │
   │ ✗ IPC-era bias          │        │ ✗ user must map IPC→BNS │        │ ✓ regime decided by code    │
   │ ✗ no sources            │        │ ✓ sources               │        │ ✓ every citation verified   │
   │ ✗ data leaves firm      │        │ ~ subscription cost     │        │ ✓ self-hosted, anonymized   │
   └─────────────────────────┘        └─────────────────────────┘        └─────────────────────────────┘
```

| # | Differentiator | How it is achieved |
|---|---|---|
| 1 | **Transition-aware by construction** | A deterministic Statutory Transition Engine decides BNS vs IPC from the event date and supplies an official crosswalk. The model does not guess the regime. |
| 2 | **Citations are verified, not trusted** | The model may cite only by context ID (`[J3]`). Code resolves every citation against a canonical index and checks that the source supports the claim. Unverifiable citations are removed, and the system fails closed. |
| 3 | **Domain-specialised through small, swappable adapters** | Separate Criminal and Corporate LoRA adapters on one shared Qwen 2.5 base. Each domain can be improved, versioned and rolled back independently at about 0.5% of full fine-tuning cost. |
| 4 | **Honest, computed quality metrics** | Grounding, IRAC compliance and PII integrity are *measured by the pipeline* and attached to every answer, not self-reported by the model. |
| 5 | **Privacy-first, fully self-hosted** | An open-weight model on firm hardware. Only anonymized `{{PLACEHOLDER}}` text reaches the model, and re-identification happens only in the UI. |
| 6 | **Output advocates can use directly** | Enforced IRAC structure with concrete action items (which petition, which forum, which section). |
| 7 | **Measurable and reproducible** | A frozen golden set, ablation ladder (B0→M3), statistical tests and versioned data and adapters. The system's benefit is demonstrated rather than claimed. |

### 2.3 Challenges of building it

```
                           ┌──────────────────────────────┐
                           │     NYAYA CO-COUNSEL         │
                           └──────────────┬───────────────┘
      ┌───────────────┬───────────────────┼───────────────────┬──────────────────┐
      ▼               ▼                   ▼                   ▼                  ▼
  LEGAL DOMAIN      DATA              MODELLING          ENGINEERING       PROFESSIONAL
  dual regime,      no clean open     hallucination,     latency vs        liability,
  non-1:1 maps,     corpus, scanned   small-model        verification,     over-reliance,
  precedent         PDFs, scarce      reasoning,         freshness,        confidentiality
  treatment         labels            evaluation         GPU budget
```

**A. Legal-domain challenges**

| Challenge | Why it is hard | Addressed in |
|---|---|---|
| Old→new mappings are **not one-to-one** | Some IPC sections were split across several BNS sections, merged, rewritten or dropped, and some BNS offences are new. A simple lookup table is not enough. | §9.4 (crosswalk with `mapping_type`), §18 |
| **Precedents cite the old law** | Decades of Supreme Court and High Court rulings interpret IPC/CrPC sections. The system must connect a ruling on IPC §420 to BNS §318(4) without claiming the court interpreted the new section. | §9.4, §10.3 (SFT-Crosswalk) |
| **Precedent status changes** | Judgments are overruled, distinguished or limited. High Court rulings bind only within that state. Citing an overruled case is almost as bad as citing a fabricated one. | §9.0 citation graph (treatment flags such as *followed* and *overruled* to be added) |
| **Transitional procedure** | Proceedings pending on 1 July 2024 continue under the old procedure (BNSS savings clause). Mixed timelines appear within a single matter. | §9.4 |
| **Mixed briefs** | Corporate fraud often raises criminal and IBC issues together. | §7 (D2/D4), §9.3 |

**B. Data challenges**

| Challenge | Why it is hard | Addressed in |
|---|---|---|
| No clean, open, machine-readable corpus | Statutes and judgments are spread across portals as PDFs, many scanned, with inconsistent formatting. | §9.0 (layout-aware parsing, OCR, QA) |
| Citation formats vary | The same judgment can appear as SCC, AIR, SCR or neutral citations, with abbreviations and typos. | §9.0 (canonical IDs and alias lists) |
| Licensing | Some commercial reporters' headnotes and editorial content are copyrighted. | §9.0, §13 (official and public sources only) |
| **Scarce labelled training data** | No public dataset of "Indian brief → verified IRAC opinion" exists, and expert annotation is slow and costly. | §10.3 (teacher-generated data with SME audit) |
| Data leakage into evaluation | Synthetic briefs built from the same judgments used for testing would inflate scores. | §10.3 (split by source judgment, deduplication) |

**C. Modelling challenges**

| Challenge | Why it is hard | Addressed in |
|---|---|---|
| Hallucination is a property of the model | Fine-tuning alone cannot guarantee factuality, and LoRA can even make fabrication sound more confident. | §9.5, §9.7 (cite-by-ID, verifier), §10.3 (refusal SFT), DPO |
| 7B models have limited reasoning depth | Multi-step legal reasoning (maintainability, then limitation, then merits) strains small models. | Deterministic tools take the load off; 14B stretch arm (§15) |
| Long documents | Judgments can run to hundreds of pages, well beyond an effective context window. | §9.0, §9.5 (paragraph-level chunks, reranking) |
| Catastrophic forgetting | Domain tuning can erode general reasoning and instruction-following. | §10.6 (replay data, general-benchmark gate) |
| **Evaluating legal quality is hard** | There is often no single right answer, and automated judges can be biased. | §11 (SME rubric, κ-calibrated judge, statistical tests) |

**D. Engineering and reliability challenges**

| Challenge | Why it is hard | Addressed in |
|---|---|---|
| Safety vs usefulness | Fail-closed gates can reject answers that are mostly good. Too many rejections and nobody uses the tool. | §9.7 (one repair pass, partial-answer policy to be tuned) |
| Latency | Retrieval, reranking, generation, verification and a possible repair pass all add up. | §3.3 SLO, §12 |
| Corpus freshness | Amendments, notifications and new judgments must flow in without breaking reproducibility. | §12 (snapshots, diff-triggered re-evaluation) |
| Multi-adapter serving | Adapter swapping, caching and composition must stay fast and deterministic. | §9.6 (vLLM multi-LoRA) |
| Limited GPU budget | Ablations multiply training runs. | §15 (QLoRA, 3B dev loop, capped grid) |

**E. Professional, ethical and regulatory challenges**

| Challenge | Why it is hard | Addressed in |
|---|---|---|
| Liability and over-reliance | A confident but wrong answer may be adopted without checking. | §13 (disclaimers, mandatory source panel, human-in-the-loop) |
| Client confidentiality and privilege | Briefs contain privileged, often sensitive, personal data. | §9.1, §13 (anonymization, self-hosting, encrypted vault) |
| Data-protection law | Processing personal data must comply with the DPDP Act, 2023. | §13 |
| Professional-conduct norms | Bar Council rules govern how advocates practise and present their work. The tool must stay an internal assistant, not a client-facing adviser. | §3.2 (non-goals), §13 |

---

## 3. Goals, Non-Goals and Success Criteria

### 3.1 Goals
- **G1.** Produce IRAC answers for criminal and corporate/insolvency briefs under Indian law.
- **G2.** Apply the **1 July 2024 statutory transition** correctly: BNS/BNSS/BSA for later events, and IPC/CrPC/IEA with a BNS cross-walk for earlier ones.
- **G3.** **Zero fabricated citations.** Every cited authority must exist in the verified corpus. When no authority is retrieved, the model states the legal principle without a citation.
- **G4.** Preserve every `{{PLACEHOLDER}}` token byte-for-byte.
- **G5.** Show measurable improvement from LoRA adaptation over the base model and over plain RAG. This is the academic contribution.
- **G6.** Meet production-grade engineering standards: reproducibility, observability, test gates and rollback.

### 3.2 Non-Goals
- Replacing an advocate's judgment. All output is advisory and needs human review.
- Handling raw, un-anonymized client data inside the model boundary.
- Covering areas of law outside Criminal, Companies Act and IBC in v1.
- Drafting final court filings (possible v2 extension).

### 3.3 Success Criteria (release gates)

| Metric | Target v1 | How measured |
|---|---|---|
| Citation existence precision | **≥ 0.99** | Every cited case/section resolved against the corpus index |
| Citation support (entailment) | ≥ 0.90 | NLI/judge check that the cited source supports the claim |
| Statutory regime correctness | ≥ 0.95 | Golden set with pre/post 1-Jul-2024 fact patterns |
| IRAC structural compliance | 1.00 | Schema validator (hard gate) |
| PII placeholder integrity | 1.00 | Token multiset equality, input vs. output (hard gate) |
| Expert rubric score (1–5) | ≥ 4.0 mean | Blind review by law faculty / advocates |
| p95 latency (7B, single GPU) | ≤ 25 s | Load test, 4k-token brief |
| LoRA uplift vs. base+RAG | Statistically significant | Paired bootstrap on golden set |

---

## 4. Review of the Source Prompt

The prompt is a strong base. Building against it surfaced a few issues that should be fixed:

| # | Observation | Recommendation |
|---|---|---|
| 1 | The example action item says *"move Section 482 BNSS petition"*. Under BNSS, **§482 is anticipatory bail** (old CrPC §438). The High Court's **inherent powers (old CrPC §482) are now BNSS §528.** | Correct the prompt to "Section 528 BNSS (formerly §482 CrPC)". This is a good early test case for the Statutory Transition Engine. |
| 2 | The prompt asks the LLM to **self-score** `citation_grounding_score`. LLM self-assessment is unreliable and could be seen as a form of hallucination. | Compute every metric **deterministically in post-processing** and append the block from code (see §9.8). |
| 3 | The YAML metrics block has no closing fence and mixes a `[SECTION]` header with YAML. | Emit a valid fenced YAML object, for example `system_quality_metrics: {…}`, so it parses. |
| 4 | "Qwen 2.5" does not specify a size. | Primary: **Qwen2.5-7B-Instruct**. Stretch: **Qwen2.5-14B/32B-Instruct** (see §15). |
| 5 | Mixed-domain briefs (for example cheating/fraud alongside a CIRP) are not addressed. | The router supports **multi-label** routing and adapter composition (see Designs D2/D4). |
| 6 | "Limitation Act, 1963" is mentioned but there is no mechanism to compute limitation periods. | Add a small deterministic **Limitation Calculator** tool (for example, Art. 137 for IBC §7/§9 applications). |

---

## 5. High-Level Architecture

```
                         ┌───────────────────────────────────────────────────────────┐
                         │                    ADVOCATE WORKBENCH (UI)                │
                         │  upload brief ─► review IRAC ─► click citations ─► feedback│
                         └───────────────▲───────────────────────────────┬───────────┘
                                         │ IRAC + metrics + source links │ brief
                                         │                               ▼
┌────────────────────────────────────────┴───────────────────────────────────────────────────┐
│                                  API GATEWAY  (FastAPI)                                     │
│              authN/Z · rate limit · request-id · audit log · schema validation              │
└───────┬───────────────────────────────────────────────────────────────────────────▲─────────┘
        │                                                                           │
        ▼                                                                           │
┌───────────────┐   ┌──────────────────┐   ┌───────────────────┐   ┌────────────────┴────────┐
│ ① PII GATEWAY │──►│ ② BRIEF ANALYZER │──►│ ③ ADAPTER ROUTER  │──►│ ⑧ POST-PROCESS & GATE   │
│ Presidio + IN │   │ date extraction  │   │ criminal/corporate│   │ IRAC validator          │
│ recognizers   │   │ issue spotting   │   │ /mixed classifier │   │ citation verifier       │
│ {{TOKEN}} map │   │ regime decision  │   └────────┬──────────┘   │ PII integrity check     │
└───────────────┘   └────────┬─────────┘            │              │ metrics computation     │
                             │                      │              └────────────▲────────────┘
                             ▼                      ▼                           │
                  ┌────────────────────┐  ┌──────────────────────────────────────┴──────────┐
                  │ ④ STATUTORY        │  │ ⑥ GENERATION ENGINE  (vLLM, multi-LoRA)         │
                  │   TRANSITION ENGINE│  │                                                 │
                  │ IPC↔BNS, CrPC↔BNSS │  │   ┌──────────────────────────────────────────┐  │
                  │ IEA↔BSA crosswalk  │  │   │   Qwen2.5-7B-Instruct  (frozen, shared)  │  │
                  └─────────┬──────────┘  │   └───────┬───────────────┬──────────────────┘  │
                            │             │       ┌───┴────┐     ┌────┴─────┐               │
                            ▼             │       │ LoRA-C │     │ LoRA-K   │  ...hot-swap  │
                  ┌────────────────────┐  │       │Criminal│     │Corporate │               │
                  │ ⑤ RETRIEVAL (RAG)  │─►│       └────────┘     └──────────┘               │
                  │ hybrid BM25+dense  │  │   structured decoding → IRAC sections           │
                  │ cross-enc rerank   │  └─────────────────────────────────────────────────┘
                  │ metadata filters   │
                  └─────────┬──────────┘
                            │
      ┌─────────────────────┴──────────────────────────────────────────────────────────┐
      │ ⑦ KNOWLEDGE LAYER                                                              │
      │  Statute store (section-level, versioned)  │  Judgment store (para-level)       │
      │  Citation index (canonical IDs, aliases)   │  Crosswalk tables │ Vector index   │
      └─────────────────────▲──────────────────────────────────────────────────────────┘
                            │ nightly / on-demand
      ┌─────────────────────┴──────────────────────────────────────────────────────────┐
      │ ⓪ INGESTION PIPELINE: MHA portal · NCLT acts/rules · IBBI regs · SC/HC judgments│
      │   fetch → parse (PDF/HTML) → normalize → segment → cite-extract → embed → index  │
      └────────────────────────────────────────────────────────────────────────────────┘

      Offline plane:  Dataset Factory ─► LoRA Trainer ─► Eval Harness ─► Adapter Registry
```

### 5.1 Request lifecycle (sequence)

```
Advocate   API     PII-GW   Analyzer  Router  Transition  Retriever  vLLM+LoRA  PostProc
   │ brief  │        │         │        │         │          │          │          │
   ├───────►│ scan   │         │        │         │          │          │          │
   │        ├───────►│ verify  │        │         │          │          │          │
   │        │        │ tokens  │        │         │          │          │          │
   │        │        ├────────►│ dates, │         │          │          │          │
   │        │        │         │ issues │         │          │          │          │
   │        │        │         ├───────►│ domain  │          │          │          │
   │        │        │         ├─────────────────►│ regime + │          │          │
   │        │        │         │        │         │ crosswalk│          │          │
   │        │        │         ├────────────────────────────►│ top-k    │          │
   │        │        │         │        │         │          │ passages │          │
   │        │        │         │        ├──────────────────────────────►│ generate │
   │        │        │         │        │ adapter_id + context bundle   │ IRAC     │
   │        │        │         │        │         │          │          ├─────────►│ verify,
   │        │        │         │        │         │          │          │ ◄─retry──┤ repair,
   │◄───────┴────────┴─────────┴────────┴─────────┴──────────┴──────────┴──────────┤ score
   │ IRAC + computed metrics + clickable sources                                   │
```

---

## 6. LoRA Primer, Applied to Qwen 2.5

### 6.1 The core idea

A pretrained weight matrix **W** (d × k) stays **frozen**. We learn a low-rank update **ΔW = B·A**, where A is (r × k) and B is (d × r), with r ≪ d, and scale it by α/r.

```
                 input x  (k-dim)
                    │
          ┌─────────┴──────────┐
          │                    │
          ▼                    ▼
 ┌──────────────────┐    ┌───────────┐
 │                  │    │  A  (r×k) │  ← trainable, init: Kaiming/Gaussian
 │   W  (d×k)       │    └─────┬─────┘
 │   FROZEN         │          │  r-dim bottleneck  (r = 8…64)
 │   (Qwen weights) │    ┌─────▼─────┐
 │                  │    │  B  (d×r) │  ← trainable, init: ZERO  (so ΔW=0 at step 0)
 └────────┬─────────┘    └─────┬─────┘
          │                    │  × (α / r)
          ▼                    ▼
          └────────►( + )◄─────┘
                      │
                      ▼
               h = W·x + (α/r)·B·A·x
```

**Why this suits our project:**
- **Few trainable parameters** (~0.5% of the model), so training fits a single 24–48 GB GPU with QLoRA.
- **Adapters are small files** (~80–320 MB), so we can keep one per domain and one per version, and roll back instantly.
- **The base model stays intact**, which limits catastrophic forgetting of general reasoning and Hindi/English ability.
- **Adapters can be hot-swapped** per request in vLLM, so one GPU serves both domains.

### 6.2 Where adapters attach inside a Qwen 2.5 decoder block

Qwen2.5-7B has **28 decoder layers**, hidden size **3584**, **28 query heads / 4 KV heads (GQA)**, and an MLP intermediate size of **18944**. We attach LoRA to **all seven linear projections**, which usually beats attention-only LoRA on domain-reasoning tasks.

```
 ╔══════════════════════ Qwen2.5 Decoder Layer  (× 28) ═══════════════════════╗
 ║                                                                            ║
 ║   x ──► RMSNorm ──┬──► q_proj [3584→3584] ◄── LoRA_q ──┐                   ║
 ║                   ├──► k_proj [3584→ 512] ◄── LoRA_k ──┼─► RoPE ─► GQA     ║
 ║                   └──► v_proj [3584→ 512] ◄── LoRA_v ──┘    Attention      ║
 ║                                                               │            ║
 ║                              o_proj [3584→3584] ◄── LoRA_o ◄──┘            ║
 ║                                     │                                      ║
 ║   x ◄──────────────── residual (+) ◄┘                                      ║
 ║   │                                                                        ║
 ║   └─► RMSNorm ──┬──► gate_proj [3584→18944] ◄── LoRA_g ──► SiLU ─┐         ║
 ║                 └──► up_proj   [3584→18944] ◄── LoRA_u ─────────(×)        ║
 ║                                                                  │         ║
 ║                          down_proj [18944→3584] ◄── LoRA_d ◄─────┘         ║
 ║                                     │                                      ║
 ║   x ◄──────────────── residual (+) ◄┘                                      ║
 ╚════════════════════════════════════════════════════════════════════════════╝

   Legend:  [in→out] = frozen Linear      ◄── LoRA_* = trainable B·A pair
```

### 6.3 Trainable parameter budget (Qwen2.5-7B, r = 16, all 7 projections)

| Projection | Shape (in→out) | LoRA params r·(in+out) |
|---|---|---|
| q_proj | 3584→3584 | 114,688 |
| k_proj | 3584→512 | 65,536 |
| v_proj | 3584→512 | 65,536 |
| o_proj | 3584→3584 | 114,688 |
| gate_proj | 3584→18944 | 360,448 |
| up_proj | 3584→18944 | 360,448 |
| down_proj | 18944→3584 | 360,448 |
| **Per layer** | | **1,441,792** |
| **× 28 layers** | | **≈ 40.4 M (≈ 0.53% of 7.6 B)** |

At r = 64 this becomes about 161 M (~2.1%). The rank sweep is part of the experiment plan (§10.5).

### 6.4 QLoRA memory picture (single GPU)

```
  Full fine-tune (bf16, 7B)                 QLoRA (4-bit NF4 base + bf16 adapters)
 ┌─────────────────────────────┐           ┌─────────────────────────────┐
 │ weights        ~15 GB       │           │ base (NF4)       ~5.5 GB    │
 │ gradients      ~15 GB       │           │ LoRA + grads     ~0.3 GB    │
 │ Adam states    ~30 GB       │           │ Adam (LoRA only) ~0.5 GB    │
 │ activations    ~10+ GB      │           │ activations*     ~6–10 GB   │
 ├─────────────────────────────┤           ├─────────────────────────────┤
 │ ≈ 70+ GB → multi-GPU        │           │ ≈ 12–17 GB → 1× 24 GB GPU ✔ │
 └─────────────────────────────┘           └─────────────────────────────┘
                                             * seq 4096, grad-checkpointing
```

---

## 7. Candidate Designs (Visual Catalogue)

Five candidate designs follow, from simplest to most ambitious. Each one is a valid academic experiment arm. §8 gives the recommendation.

---

### D1 — Single Unified Legal Adapter ("One LoRA to rule them all")

```
                      ┌──────────────────────────────┐
     brief ─► RAG ───►│ Qwen2.5-7B (frozen)          │
                      │   + LoRA-LEGAL (crim+corp)   │───► IRAC
                      └──────────────────────────────┘
                                  ▲
               train on mixed criminal + corporate SFT data
```

| Pros | Cons |
|---|---|
| Simplest to train, serve and evaluate | Domain interference: corporate style bleeds into criminal answers and vice versa |
| One artifact to version | Cannot update one domain without retraining both |
| Good **baseline** for the paper | Data imbalance (criminal data usually dominates) |

**Role:** baseline arm B1.

---

### D2 — Domain-Routed Multi-Adapter (★ recommended core)

```
                                   ┌───────────────┐
                                   │ Domain Router │  (small classifier: Qwen2.5-0.5B
                   brief ─────────►│ crim|corp|mix │   + LoRA, or fine-tuned ModernBERT)
                                   └──────┬────────┘
                    ┌─────────────────────┼─────────────────────┐
                    ▼                     ▼                     ▼
             adapter = C           adapter = C ⊕ K         adapter = K
                    │                     │                     │
   ┌────────────────┴─────────────────────┴─────────────────────┴───────────────┐
   │                   vLLM  (one base model resident in GPU)                   │
   │   ┌───────────────────────────────────────────────────────────────────┐    │
   │   │                  Qwen2.5-7B-Instruct  — FROZEN                    │    │
   │   └───────────────────────────────────────────────────────────────────┘    │
   │        ▲ LoRA-C  (Criminal: BNS/BNSS/BSA, IPC crosswalk, bail, quash)      │
   │        ▲ LoRA-K  (Corporate: Companies Act, IBC, NCLT/NCLAT procedure)     │
   │        (adapters in GPU LRU cache, swapped per request, no reload)         │
   └────────────────────────────────────────────────────────────────────────────┘
```

For **mixed** briefs there are two options: (a) run both adapters and merge the IRAC sections in the post-processor, or (b) use a pre-built **merged adapter** (TIES/DARE merge of C and K) registered as a third adapter `LoRA-CK`.

| Pros | Cons |
|---|---|
| Clean separation; each domain is retrained on its own | Needs a router, which is another component to evaluate |
| Serves both domains from one GPU (multi-LoRA) | Mixed briefs need composition logic |
| Maps directly onto the prompt ("specialized LoRA adapter layers for Criminal and Corporate") | |

---

### D3 — Hierarchical / Stacked Adapters (Legal-Base → Domain → Task)

```
   ┌───────────────────────────────────────────────────────────────┐
   │ Qwen2.5-7B  FROZEN                                            │
   ├───────────────────────────────────────────────────────────────┤
   │ L1  LoRA-INDIA-LAW   (continued pre-training on statutes,     │  r=64, trained once
   │                       judgments: vocabulary, citation style)  │  then MERGED into base
   ├───────────────────────────────────────────────────────────────┤
   │ L2  LoRA-C  |  LoRA-K    (domain SFT on IRAC tasks)           │  r=16, hot-swappable
   ├───────────────────────────────────────────────────────────────┤
   │ L3  LoRA-TASK (optional): bail-app | quash | CIRP | 8-notice  │  r=8,  niche skills
   └───────────────────────────────────────────────────────────────┘

     Train order:  L1 (DAPT) ──merge──► new base ──► L2 (SFT) ──► L3 (SFT/DPO)
```

| Pros | Cons |
|---|---|
| Domain-adaptive pre-training (DAPT) builds Indian legal vocabulary once | L1 merge means a new base artifact (≈15 GB) to version |
| Task adapters are tiny and cheap | More training stages, so more to reproduce |
| Strong research story (ablate each layer) | Stacking more than 2 LoRAs at inference is not natively supported in vLLM; L3 must be merged into L2 or served separately |

**Role:** a stretch experiment. **L1 + L2 is recommended if compute allows.**

---

### D4 — Mixture-of-LoRA-Experts (learned gating, research arm)

```
                            token hidden state h
                                   │
                         ┌─────────┴─────────┐
                         │  Gating network   │  softmax over experts (per token or per layer)
                         └──┬──────┬──────┬──┘
                        g1  │  g2  │  g3  │
                            ▼      ▼      ▼
       W·h  +   g1·B₁A₁h  + g2·B₂A₂h + g3·B₃A₃h
                (Criminal)  (Corporate) (Procedure/Evidence)
```

| Pros | Cons |
|---|---|
| Handles mixed briefs naturally, with blending learned per token | Custom modelling code; not supported by vLLM multi-LoRA today |
| Novel academic contribution | Harder to debug, attribute and certify, which is weaker for "production grade" |
| | Router collapse and load-imbalance issues |

**Role:** optional research extension, only after D2 ships.

---

### D5 — Agentic Tool-Using Co-Counsel (LoRA teaches tool use)

```
      ┌──────────────────────────────────────────────────────────────────┐
      │ Qwen2.5-7B + LoRA-AGENT   (trained on ReAct / function-call traces)│
      └───────┬──────────────────────────────────────────────────────▲───┘
              │ thought → tool call                        observation │
              ▼                                                        │
   ┌───────────────────┬───────────────────┬───────────────────┬───────┴──────────┐
   │ search_statute()  │ search_judgment() │ crosswalk(ipc_s)  │ limitation(dates)│
   │ verify_citation() │ get_section_text()│ compute_threshold │ irac_validate()  │
   └───────────────────┴───────────────────┴───────────────────┴──────────────────┘
```

| Pros | Cons |
|---|---|
| The model looks things up itself and adds retrieval passes as needed | Latency and cost grow with the number of steps |
| Tools are deterministic and testable | Needs high-quality trajectory data |
| Qwen 2.5 has native function-calling support | More failure modes (loops, bad tool arguments) |

**Role:** v2 evolution. Its **tools** (crosswalk, limitation, citation verification) are already built in v1 as pipeline steps, so the upgrade path is smooth.

---

### 7.6 Design Comparison Matrix

| Criterion | D1 Unified | **D2 Routed** | D3 Stacked | D4 MoLE | D5 Agentic |
|---|:--:|:--:|:--:|:--:|:--:|
| Build complexity | ★ | ★★ | ★★★ | ★★★★★ | ★★★★ |
| Serving simplicity (vLLM) | ★★★★★ | ★★★★ | ★★★ | ★ | ★★★ |
| Domain isolation / updatability | ★ | ★★★★★ | ★★★★ | ★★★ | ★★★★ |
| Mixed-brief handling | ★★★ | ★★★ | ★★★ | ★★★★★ | ★★★★ |
| Hallucination control | ★★★ | ★★★★ | ★★★★ | ★★★ | ★★★★★ |
| Academic novelty | ★ | ★★★ | ★★★★ | ★★★★★ | ★★★★ |
| Production readiness | ★★★★ | ★★★★★ | ★★★★ | ★★ | ★★★ |

---

## 8. Recommended Design and Rationale

> **Build D2 (Domain-Routed Multi-Adapter), with D3's L1 legal-DAPT layer as a stretch goal, on top of a deterministic retrieve-verify pipeline. Use D1 as the baseline. Keep D5's tools ready for v2.**

```
  ┌─────────────────────────── EXPERIMENT ARMS (for the paper) ──────────────────────────┐
  │  B0  Qwen2.5-7B-Instruct, prompt only                                                │
  │  B1  B0 + RAG                                                                        │
  │  B2  B1 + D1 unified LoRA                                                            │
  │  M1  B1 + D2 routed LoRA-C / LoRA-K                ◄── primary system                │
  │  M2  M1 + D3 L1 legal-DAPT (merged)                ◄── stretch                       │
  │  M3  M1 + DPO stage for citation refusal           ◄── hallucination study           │
  └──────────────────────────────────────────────────────────────────────────────────────┘
```

**Why this design:**
1. It matches the brief exactly ("specialized LoRA adapter layers for Criminal and Corporate").
2. Every piece can be served by standard, maintained infrastructure (vLLM multi-LoRA).
3. It gives a clean ablation ladder (B0→M3) that isolates the contribution of LoRA.
4. Hallucination control does **not** depend on the model behaving well: the verifier is a hard gate.

---

## 9. Core Components: Approach

### 9.0 Ingestion Pipeline and Knowledge Layer

```
 SOURCES                    FETCH           PARSE               NORMALIZE / SEGMENT          INDEX
 ─────────────────────      ─────────       ─────────────       ──────────────────────       ────────────────
 MHA new-criminal-laws ──┐                  PDF: PyMuPDF/        Statute → Act/Chapter/       Postgres (canonical
 NCLT act-rule         ──┤  polite crawler  Docling (layout)     Section/Sub-section/         records, versions)
 IBBI regulations      ──┼─► (robots, ETag, ─► HTML: selectolax ─► Proviso/Explanation/      ─► OpenSearch (BM25)
 India Code (statutes) ──┤   checksum,       OCR fallback:        Illustration                 Qdrant (dense)
 SC/HC judgments       ──┘   provenance)     Tesseract           Judgment → headnote/paras/   Citation graph
   (public reporters,                                             ratio + citations out
    court portals)
```

**Key principles**
- **Provenance on every chunk:** `source_url`, `fetched_at`, `sha256`, `act_id`, `section_no`, `effective_from`, `effective_to`.
- **Section-aware chunking**, never fixed-size chunking. One chunk is one section or sub-section, with its parent chapter title prepended. Judgments are chunked by paragraph with the case header attached.
- **A canonical citation ID** for every judgment (for example `SC:2018:BK-EDU-SERVICES-v-PARAG-GUPTA`) with an alias list covering SCC, AIR, SCR and neutral citations. The verifier checks against this ID.
- **Crosswalk tables** (IPC↔BNS, CrPC↔BNSS, IEA↔BSA) are loaded from the official MHA comparison documents as **structured data**, reviewed by a person, and versioned.
- **Licensing:** use only publicly available official texts and judgments whose terms permit it, and record licence metadata per source.

### 9.1 ① PII Gateway

```
 raw brief ─► [already anonymized?] ──yes──► token inventory ─► pass
                     │ no (defence in depth)
                     ▼
               Presidio Analyzer + custom Indian recognizers
               (PAN, Aadhaar, IFSC, GSTIN, CIN, DIN, UPI, Indian phone, vehicle reg)
                     ▼
               Anonymizer → {{PERSON_n}}, {{ORGANIZATION_n}}, {{IN_PAN_n}} …
               mapping vault (encrypted, never sent to LLM, per-matter key)
```
- **Token inventory:** a multiset of all `{{…}}` tokens captured on the way in and checked on the way out (§9.8).
- The LoRA is trained on placeholder-rich data, so the model learns that these tokens are inert and must be preserved.
- Re-identification happens **only** in the UI, for authorized users.

### 9.2 ② Brief Analyzer
- Extracts **event dates** (offence date, default date, demand-notice date) with a date parser and an LLM extraction pass. Output is a typed JSON schema that is validated.
- Spots issues: a candidate list of legal questions (1–3), each tagged `substantive | maintainability | procedural`.
- Output: `BriefFacts{dates[], parties[], amounts[], issues[], jurisdiction}`.

### 9.3 ③ Adapter Router
- Multi-label classifier over `{criminal, corporate}` with a confidence score.
- v1 implementation: **Qwen2.5-0.5B + LoRA** classifier, or a fine-tuned encoder. Target ≥ 0.97 macro-F1.
- Policy: `p_crim>τ and p_corp>τ → mixed`. Below the confidence floor, fall back to the D1 unified adapter and flag the output for review.

### 9.4 ④ Statutory Transition Engine (deterministic)

```
                    event_date
                        │
            ┌───────────┴────────────┐
            │  event_date ≥ 2024-07-01 ?
            └───────┬───────────┬────┘
                 yes│           │no
                    ▼           ▼
        PRIMARY = BNS/BNSS/BSA   PRIMARY = IPC/CrPC/IEA
        (crosswalk shown for      + MANDATORY crosswalk → BNS/BNSS/BSA
         reference to old law)    (procedure: check BNSS §531 savings for
                                   proceedings pending on 1-Jul-2024)
```

Example crosswalk rows (to be verified by the legal SME against the official MHA tables):

| Old | New | Subject |
|---|---|---|
| IPC §302 | BNS §103 | Murder |
| IPC §420 | BNS §318(4) | Cheating |
| CrPC §438 | BNSS §482 | Anticipatory bail |
| CrPC §439 | BNSS §483 | Special powers of HC/Sessions re bail |
| CrPC §482 | BNSS §528 | Inherent powers of High Court |
| IEA §65B | BSA §63 | Admissibility of electronic records |

The engine's output is injected into the prompt as a **binding instruction block**. The IRAC validator then confirms that the RULE section names the correct primary regime.

### 9.5 ⑤ Retrieval Layer (Hybrid RAG)

```
 query builder (issues + facts + crosswalk sections)
        │
        ├──► BM25 (OpenSearch)   ── exact section numbers, case names
        ├──► Dense (Qdrant, bge-m3 / multilingual-e5) ── semantic
        │
        ▼
   Reciprocal-Rank Fusion ─► metadata filter (regime, domain, effective date)
        │
        ▼
   Cross-encoder rerank (bge-reranker-v2-m3) ─► top 8–12 passages
        │
        ▼
   Context bundle with stable IDs:  [S1] BNS §318 …   [J3] <case>, para 14 …
```
- **Exact-match boosting** for tokens like "Section 7 IBC" and "Article 137".
- Every passage has a **stable bracket ID**. The model must cite by ID (`[J3]`), and the post-processor turns IDs into full citations. **The model never writes a volume or page number itself.** This is the main structural defence against fabricated citations.

### 9.6 ⑥ Generation Engine
- **vLLM** with `--enable-lora --max-loras 4 --max-lora-rank 64`, serving Qwen2.5-7B-Instruct (bf16 or AWQ).
- **Structured output:** guided decoding (JSON schema or regex) forces the four IRAC headers in order. Temperature is 0.1–0.3 and the seed is fixed for reproducibility.
- **Prompt assembly:** system role (cleaned-up version of the source prompt), regime block, context bundle, then the anonymized brief.

### 9.7 ⑦ Citation Verifier (hard gate)

```
 draft IRAC ─► extract citations (regex + ID refs) ─┬─► resolve to canonical ID?
                                                    │        no → STRIP + downgrade
                                                    │             to "principle only"
                                                    ├─► cited ID ∈ retrieved context?
                                                    │        no → flag ungrounded
                                                    └─► NLI(passage ⊨ claim) ≥ θ ?
                                                             no → flag weak support
                        ▼
      if any hard failure → ONE repair pass (feedback to LLM) → re-verify → else fail-closed
```

### 9.8 ⑧ Post-Processor and Computed Metrics

The metrics block is **computed**, not generated:

```yaml
system_quality_metrics:
  statutory_alignment: VERIFIED_BNS        # from Transition Engine + RULE-section check
  citation_grounding_score: 0.92           # grounded_citations / total_citations
  citation_existence: 1.00                 # resolved / total
  irac_compliance: PASSED                  # schema validator
  pii_integrity: PRESERVED                 # token multiset equality
  adapter: lora-criminal@1.3.0
  base_model: Qwen2.5-7B-Instruct@<sha>
  corpus_snapshot: 2026-09-20
  request_id: 7f3c…
```

**Fail-closed policy:** if the IRAC or PII gate fails after the repair pass, return an error with diagnostics. Never return an unverified answer.

---

## 10. LoRA Training Program

### 10.1 Training pipeline

```
 ┌────────────┐   ┌──────────────┐   ┌──────────────┐   ┌───────────┐   ┌──────────┐   ┌──────────┐
 │ Corpus     │──►│ Dataset      │──►│ Human review │──►│ Stage A   │──►│ Stage B  │──►│ Stage C  │
 │ snapshot   │   │ Factory      │   │ (law SMEs,   │   │ DAPT-LoRA │   │ SFT-LoRA │   │ DPO/ORPO │
 │ (DVC)      │   │ teacher-gen  │   │ 10–20% audit)│   │ (optional)│   │ per      │   │ citation │
 └────────────┘   │ + templates  │   └──────────────┘   │ L1, merge │   │ domain   │   │ honesty  │
                  └──────────────┘                      └───────────┘   └──────────┘   └────┬─────┘
                                                                                             ▼
                                         ┌──────────┐    ┌───────────────┐    ┌──────────────────┐
                                         │ Registry │◄───│ Eval gates    │◄───│ Adapter artifact │
                                         │ (MLflow) │    │ (§11)         │    │ safetensors+card │
                                         └──────────┘    └───────────────┘    └──────────────────┘
```

### 10.2 What each adapter learns (and does not)

| LoRA should learn | LoRA should NOT be relied on for |
|---|---|
| IRAC discipline and legal writing register | Memorising section text verbatim |
| BNS/BNSS/BSA terminology and cross-walk reasoning | Memorising citations (volume/page/year) |
| When to say "principle only, no authority retrieved" | Up-to-date amendments (retrieval covers these) |
| Placeholder preservation | Final legal judgment |
| Citing only by context ID `[S#]/[J#]` | |
| Procedural checklists (bail, quashing, §7/§9 IBC) | |

### 10.3 Dataset design

| Set | Source | Size target (per domain) | Format |
|---|---|---|---|
| **SFT-IRAC** | Synthetic briefs from real fact patterns in judgments. A teacher LLM drafts answers with retrieved context; SMEs audit a sample | 3k–6k | (system, context bundle, brief) → IRAC |
| **SFT-Crosswalk** | Pre/post 1-Jul-2024 variants of the same facts | 1k | brief → correct regime + mapping |
| **SFT-Refusal** | Context deliberately missing the relevant authority | 800 | must state principle, no citation |
| **SFT-PII** | Heavy placeholder density, adversarial tokens | 500 | exact-token preservation |
| **DPO pairs** | chosen = grounded, rejected = fabricated or wrong-regime citation | 2k | preference pairs |
| **Held-out golden set** | Hand-written by SMEs, **never** seen in training | 150–300 | with gold issues/rules/citations |

**Anti-leakage:** split by source judgment, not by sample, and deduplicate with MinHash. The golden set is frozen and hashed.

### 10.4 Hyperparameters (starting point)

| Param | Stage A (DAPT, optional) | Stage B (SFT) | Stage C (DPO) |
|---|---|---|---|
| Method | QLoRA NF4 | QLoRA NF4 / bf16 LoRA | LoRA on top of SFT adapter |
| Rank r / α | 64 / 128 | 16 / 32 | 16 / 32 |
| Target modules | all 7 linear | all 7 linear | all 7 linear |
| Dropout | 0.05 | 0.05 | 0.05 |
| LR / schedule | 1e-4 cosine | 2e-4 cosine, 3% warmup | 5e-6, β = 0.1 |
| Epochs | 1 | 2–3 (early-stop on val) | 1 |
| Seq length | 4096 | 4096–8192 | 4096 |
| Effective batch | 64 | 32 | 16 |
| Loss masking | full text | **completion-only** (mask prompt and context) | — |
| Tricks | packing | NEFTune (ablate), gradient checkpointing | — |

### 10.5 Ablations (the academic core)

```
  rank r            ∈ {4, 8, 16, 32, 64}
  target modules    ∈ {attn-only (q,v), attn-all, all-linear}
  variant           ∈ {LoRA, QLoRA, DoRA, rsLoRA}
  data mix          ∈ {IRAC only, +Crosswalk, +Refusal, +PII}
  stages            ∈ {SFT, SFT+DPO, DAPT+SFT+DPO}
  composition (mix) ∈ {run-both-merge-text, linear merge, TIES, DARE}
```
Each run logs config, data hash, seed, metrics and adapter hash to MLflow, which gives a fully reproducible results table.

### 10.6 Guarding against forgetting
- Include 5–10% **general instruction data** in the SFT mix, as replay.
- Track a general benchmark (a small MMLU/IFEval subset) per run; a regression of more than 2 points blocks promotion.

---

## 11. Evaluation Framework

```
            ┌──────────────── EVAL HARNESS (runs in CI on every adapter / prompt change) ───────────────┐
            │                                                                                          │
 golden ───►│  ① Structural   IRAC schema, header order, 1–3 issues         → hard gate (must = 1.0)   │
 set        │  ② PII          token multiset equality                        → hard gate (must = 1.0)   │
            │  ③ Regime       pre/post 2024 correctness                      → gate ≥ 0.95              │
            │  ④ Citation     existence, grounding, NLI support              → gate ≥ 0.99 / 0.90       │
            │  ⑤ Retrieval    Recall@k, nDCG@10 for gold authorities         → tracked                  │
            │  ⑥ Quality      LLM-judge (rubric) + blind SME scoring (1–5)   → gate ≥ 4.0 (SME sample)  │
            │  ⑦ Robustness   prompt-injection in brief, adversarial tokens  → gate: 0 policy breaches  │
            │  ⑧ Perf         p50/p95 latency, tokens/s, GPU mem             → SLO check                │
            └──────────────────────────────────────────────────────────────────────────────────────────┘
                                             │
                                  report.html + MLflow + badge
```

- **Statistical rigour:** paired bootstrap confidence intervals between arms, and McNemar's test on pass/fail gates.
- **LLM-as-judge** uses a *different* model family from the generator, with a fixed rubric and calibration against SME scores (report Cohen's κ).
- **Human evaluation protocol:** two annotators, blind to the arm, with disagreements adjudicated.

---

## 12. Reliability, MLOps and Observability

```
  git push ─► CI: lint · type-check · unit · contract tests ─► eval-lite (50 cases) ─► build image
                                                                                        │
  adapter trained ─► full eval (golden set) ─► gates pass? ──no──► reject (report)       │
                                                    │yes                                 │
                                                    ▼                                    ▼
                                  Registry: lora-criminal@1.4.0 (Staging) ─► canary 10% ─► Production
                                                                     ▲ auto-rollback on SLO/gate breach
```

| Concern | Approach |
|---|---|
| Versioning | Git (code), DVC (data/corpus snapshots), MLflow registry (adapters, SemVer), image digests |
| Reproducibility | Pinned deps (uv lock), fixed seeds, recorded CUDA/driver versions, config-as-code (Hydra) |
| Observability | OpenTelemetry traces per stage; Prometheus + Grafana; Langfuse for prompt/response traces (PII-safe) |
| Reliability | Timeouts per stage, retry with jitter on retrieval, circuit breaker on LLM, fail-closed gates, health/readiness probes |
| Drift | Weekly re-run of golden set; corpus-change diff triggers re-index plus targeted re-eval |
| Feedback loop | Advocate thumbs/edits → review queue → curated examples for the next SFT/DPO round |
| Testing pyramid | Unit (crosswalk, date logic, verifier) → contract (API schemas) → integration (pipeline with a mock LLM) → eval (real model) |

---

## 13. Security, Privacy and Responsible AI

- **Data minimisation:** the LLM only ever sees anonymized text. The mapping vault is encrypted (AES-256) with per-matter keys and access-logged.
- **Self-hosted inference.** No client data leaves firm infrastructure, and teacher-model data generation uses only public corpus text and synthetic briefs.
- **Prompt-injection defence:** the brief and retrieved text are wrapped as data, instructions inside them are ignored, and a red-team suite runs in CI.
- **RBAC and audit:** every request is logged with user, matter, adapter version, corpus snapshot and output hash.
- **Disclaimers:** the UI labels every answer as AI-assisted analysis that requires advocate review, in line with Bar Council professional-conduct expectations.
- **Model card and data sheet** for each adapter: intended use, limitations, evaluation results, known failure modes.
- **Licences:** Qwen 2.5 licence terms checked for the chosen size, and corpus source terms recorded.

---

## 14. Technology Stack

| Layer | Choice | Alternatives |
|---|---|---|
| Base model | Qwen2.5-7B-Instruct (primary), 14B/32B (stretch) | Qwen2.5-3B for low-resource dev |
| Fine-tuning | Hugging Face PEFT + TRL (SFTTrainer, DPOTrainer), bitsandbytes | Unsloth (faster QLoRA), Axolotl, LLaMA-Factory |
| Serving | vLLM (multi-LoRA, guided decoding, OpenAI-compatible API) | SGLang, TGI |
| Retrieval | OpenSearch (BM25) + Qdrant (dense), bge-m3 embeddings, bge-reranker-v2-m3 | pgvector, Elasticsearch |
| Orchestration | Plain Python services + Pydantic schemas (explicit, testable) | LangGraph (for D5 agentic) |
| PII | Microsoft Presidio + custom Indian recognizers | spaCy NER custom |
| Parsing | Docling / PyMuPDF, selectolax, Tesseract OCR | Unstructured |
| API / UI | FastAPI; Next.js or Streamlit workbench | Gradio |
| Data / ML ops | DVC, MLflow, Hydra, Prefect (pipelines) | W&B, Airflow |
| Observability | OpenTelemetry, Prometheus, Grafana, Langfuse | Arize Phoenix |
| Packaging | Docker, docker-compose (dev); k8s + GPU operator (prod-like) | — |

---

## 15. Compute Plan and Budget

| Activity | Model | Hardware | Est. time |
|---|---|---|---|
| Dev / debugging | Qwen2.5-1.5B/3B | Laptop GPU or 1× T4 | — |
| SFT QLoRA per domain | 7B | 1× 24 GB (RTX 4090 / L4 / A10) | ~4–8 h per run |
| DAPT L1 (optional) | 7B | 1× A100 40/80 GB | ~12–24 h |
| DPO | 7B | 1× 24–48 GB | ~2–4 h |
| Stretch SFT | 14B QLoRA | 1× A100 80 GB | ~10–16 h |
| Serving | 7B bf16 + 2–4 LoRAs | 1× 24 GB (AWQ) or 1× 48 GB (bf16) | continuous |

Ablation budget (§10.5): roughly 25–35 runs, or about 150–250 GPU-hours on a 24 GB class GPU. This fits academic cloud credits or a university cluster.

---

## 16. Repository Layout

```
nyaya-co-counsel/
├── configs/                  # Hydra configs: data, train, serve, eval
├── data/                     # DVC-tracked (raw/, interim/, processed/, golden/)
├── src/nyaya/
│   ├── ingestion/            # crawlers, parsers, segmenters, citation extractors
│   ├── knowledge/            # statute/judgment stores, crosswalk, citation index
│   ├── pii/                  # presidio recognizers, token inventory, vault client
│   ├── analyzer/             # date/issue extraction
│   ├── transition/           # statutory regime engine + limitation calculator
│   ├── retrieval/            # hybrid search, fusion, rerank, context bundler
│   ├── router/               # domain classifier
│   ├── generation/           # prompt builder, vLLM client, guided decoding schemas
│   ├── verify/               # IRAC validator, citation verifier, NLI, metrics
│   ├── api/                  # FastAPI app, auth, audit
│   └── common/               # schemas (pydantic), telemetry, config
├── training/
│   ├── dataset_factory/      # synthetic brief gen, templating, dedup, splits
│   ├── sft.py  dpo.py  dapt.py
│   └── merge.py              # TIES/DARE adapter composition
├── eval/                     # harness, rubrics, judge prompts, reports
├── serving/                  # vLLM launch configs, docker, k8s manifests
├── ui/                       # advocate workbench
├── tests/                    # unit / contract / integration
└── docs/                     # this proposal, ADRs, model cards, data sheets
```

---

## 17. Delivery Roadmap

```
 Phase  Weeks   ───────────────────────────────────────────────────────────────────────►
 P0      1–2    ██ Foundations: repo, CI, configs, prompt fixes (§4), golden-set spec
 P1      2–5      ████ Ingestion + knowledge layer + crosswalk tables + citation index
 P2      4–7         ████ Retrieval, PII gateway, transition engine, verifier   → B0/B1 baselines
 P3      6–10            █████ Dataset factory + SME audit + SFT LoRA-C / LoRA-K → B2, M1
 P4      9–12                  ████ Router, vLLM multi-LoRA serving, post-processor, UI
 P5     11–14                     ████ DPO (M3), optional DAPT (M2), full ablations
 P6     13–16                        ████ Hardening: load test, red-team, observability,
                                          canary/rollback drills, model cards, paper write-up
```

**Milestone exits**
- **P2 exit:** end-to-end RAG answer with the verifier; baseline numbers recorded.
- **P3 exit:** M1 beats B1 on golden set with statistical significance.
- **P6 exit:** all §3.3 gates green; reproducible from a clean clone with `make reproduce`.

---

## 18. Risks and Mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|:--:|:--:|---|
| Fabricated or mis-attributed citations | Med | **Severe** | Cite-by-ID only, canonical citation index, hard verifier gate, DPO refusal training |
| Wrong regime (IPC vs BNS) | Med | High | Deterministic transition engine, crosswalk-specific SFT, regime gate |
| Scarce high-quality training data | High | High | Teacher-generated plus SME audit; templates from real judgments; start small and iterate |
| Crosswalk errors (non-1:1 mappings, split sections) | Med | High | Human-reviewed tables with a `mapping_type` field (1:1, split, merged, new, repealed) |
| Corpus parsing noise (scanned PDFs) | High | Med | Layout-aware parsing, OCR confidence thresholds, spot-check QA |
| LLM-judge bias | Med | Med | Different model family, κ calibration against SMEs |
| GPU budget overrun | Med | Med | 3B dev loop, QLoRA, capped ablation grid |
| Over-reliance by users | Med | High | UI disclaimers, mandatory source panel, confidence flags |
| Source-site changes / availability | Med | Low | Snapshots with checksums, cached corpus, crawler contract tests |

---

## 19. Open Decisions

1. **Model size:** 7B only, or 7B plus a 14B comparison arm?
2. **Judgment source(s):** which public reporters or portals, and their licence terms?
3. **SME availability:** number of reviewer-hours for data audit and human evaluation.
4. **Mixed-brief strategy:** run both adapters and merge text, or a merged `LoRA-CK` adapter (decided empirically in §10.5)?
5. **UI depth:** Streamlit (fast) or Next.js (production-like)?
6. **Language scope:** English only for v1, or Hindi briefs as well?

---

## 20. Appendix: Glossary

| Term | Meaning |
|---|---|
| **LoRA** | Low-Rank Adaptation: trains small matrices B·A added to frozen weights |
| **QLoRA** | LoRA over a 4-bit (NF4) quantized frozen base model |
| **DoRA / rsLoRA** | LoRA variants (weight-decomposed; rank-stabilised scaling) |
| **DAPT** | Domain-Adaptive Pre-Training: continued next-token training on domain text |
| **SFT** | Supervised Fine-Tuning on instruction → response pairs |
| **DPO / ORPO** | Preference optimisation from chosen/rejected pairs, without a reward model |
| **TIES / DARE** | Methods for merging multiple adapters with less interference |
| **RAG** | Retrieval-Augmented Generation |
| **RRF** | Reciprocal Rank Fusion: combining ranked lists from several retrievers |
| **IRAC** | Issue, Rule, Application, Conclusion |
| **BNS / BNSS / BSA** | Bharatiya Nyaya Sanhita / Nagarik Suraksha Sanhita / Sakshya Adhiniyam, 2023 |
| **CIRP** | Corporate Insolvency Resolution Process (IBC) |
| **GQA** | Grouped-Query Attention (Qwen2.5 uses fewer KV heads than query heads) |

---
*End of proposal v0.1. Next step: review the open decisions (§19) and approve Phase P0.*












