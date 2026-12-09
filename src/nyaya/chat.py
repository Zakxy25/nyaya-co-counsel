"""Conversational answers for questions and general messages (not case facts).

"What is anticipatory bail?" deserves a short plain answer, not a forced IRAC analysis. For
a legal question the answer is grounded in a few retrieved passages, cited as [S1]/[J1] and
listed under SOURCES. Every section the answer names is still checked against those
passages; anything unverified is reported back as a caution, not silently shown as fact.
The message goes through the PII gateway first, like a brief.
"""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, Field

from nyaya.common.schemas import ContextBundle
from nyaya.generation.llm import Message, render_context
from nyaya.intake import _LEGAL
from nyaya.knowledge.crosswalk import Crosswalk, load_crosswalk
from nyaya.pii.gateway import anonymize
from nyaya.pipeline import resolve_ids
from nyaya.retrieval.memory import Retriever
from nyaya.verify.citations import verify_citations

SYSTEM = """You are Nyaya Co-Counsel, a research assistant for advocates working on Indian \
criminal law (BNS/BNSS/BSA and the repealed IPC/CrPC/Evidence Act), the IT Act, the \
Insolvency and Bankruptcy Code, the Companies Act 2013, the Real Estate (Regulation and \
Development) Act 2016 (RERA) and the Consumer Protection Act 2019.

Answer conversationally, clearly and briefly (at most about 200 words), in plain language.
- For a legal question, rely on the passages in <context> and cite them by ID, e.g. [S1] or \
[J2]. Name a section only if it appears in <context>. If the passages do not cover the \
question, say so plainly instead of guessing, and never invent section numbers or cases.
- Never write law-report citations (SCC, AIR, SCR, INSC); cite judgments only by [J#].
- For anything unrelated to law, reply in a sentence or two and say what you can help with.
- For a specific client problem, suggest the user describe the facts with dates so you can \
run a full IRAC analysis.
- Copy any {{PLACEHOLDER}} token exactly. This is general information, not legal advice."""

CHAT_K = 6


def old_law_counterparts(ctx: ContextBundle, crosswalk: Crosswalk) -> set[str]:
    """Old-law sections whose new-law version was retrieved (e.g. CrPC:439 for BNSS:483(1)).

    An answer may name "Section 439 CrPC" when it is explaining BNSS 483; that is not a
    hallucination, so these count as grounded.
    """
    out: set[str] = set()
    for p in ctx.passages:
        if not p.ref_id.startswith("S"):
            continue
        for sid in {p.canonical_id, p.canonical_id.split("(")[0]}:
            for row in crosswalk.backward(sid):
                out |= {*row.new, *([row.old] if row.old else [])}
    return out


class ChatClient(Protocol):
    def chat(self, messages: list[Message], max_tokens: int = 500) -> str: ...


class ChatAnswer(BaseModel):
    markdown: str
    cautions: list[str] = Field(default_factory=list)
    vault_mapping: dict[str, str] = Field(default_factory=dict, exclude=True)


def answer(
    message: str,
    llm: ChatClient,
    retriever: Retriever | None,
    history: list[Message] | None = None,
    crosswalk: Crosswalk | None = None,
) -> ChatAnswer:
    anon = anonymize(message)
    ctx = ContextBundle()
    if retriever is not None and _LEGAL.search(anon.text):
        ctx = retriever.retrieve(anon.text, k=CHAT_K)
    user = f"{render_context(ctx)}\n\n<question>\n{anon.text}\n</question>"
    messages: list[Message] = [
        {"role": "system", "content": SYSTEM},
        *(history or [])[-4:],
        {"role": "user", "content": user},
    ]
    text = llm.chat(messages).strip()
    allowed = old_law_counterparts(ctx, crosswalk or load_crosswalk())
    checked = verify_citations(text, ctx, allowed_sections=allowed)
    cautions = [f"Not verified: {e}" for e in checked.hard_failures]
    return ChatAnswer(
        markdown=resolve_ids(checked.cleaned_text, ctx),
        cautions=cautions,
        vault_mapping=anon.mapping,
    )
