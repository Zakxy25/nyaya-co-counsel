"""In-memory retriever for tests and the B0/B1 dev loop.

Implements the same interface the hybrid OpenSearch+Qdrant retriever will (P2): take a query
and filters, return a ContextBundle with stable [S#]/[J#] IDs. Includes exact-match boosting
for section numbers (§9.5).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

from nyaya.common.schemas import ContextBundle, ContextPassage

_TOK = re.compile(r"[a-z0-9]+(?:\([0-9a-z]+\))?")
_SUFFIXES = ("ations", "ation", "ings", "ing", "ies", "ied", "es", "ed", "ly", "s", "e")


def _stem(t: str) -> str:
    """Light suffix stripping so "cheating"/"cheats" and "induced"/"induces" match."""
    if not t.isalpha() or len(t) <= 4:
        return t
    for suf in _SUFFIXES:
        if t.endswith(suf) and len(t) - len(suf) >= 4:
            return t[: -len(suf)] + ("y" if suf in ("ies", "ied") else "")
    return t


def _terms(text: str) -> list[str]:
    return [_stem(t) for t in _TOK.findall(text.lower())]


class Document(BaseModel):
    canonical_id: str
    title: str
    text: str
    kind: str  # "S" statute | "J" judgment
    acts: list[str] = []
    source_url: str | None = None
    para: int | None = None


class Retriever(Protocol):
    def retrieve(
        self,
        query: str,
        k: int = 8,
        acts: list[str] | None = None,
        also: list[str] | None = None,
    ) -> ContextBundle: ...


# Weight of each extra short query (`also`) relative to the brief in rank fusion.
TERM_WEIGHT = 0.5


def rrf(weighted: list[tuple[list[int], float]], k: int = 60) -> list[int]:
    """Weighted Reciprocal Rank Fusion of several rankings, best first."""
    fused: dict[int, float] = {}
    for ranked, weight in weighted:
        for r, i in enumerate(ranked):
            fused[i] = fused.get(i, 0.0) + weight / (k + r + 1)
    return sorted(fused, key=lambda i: -fused[i])


class InMemoryRetriever:
    """BM25 (k1, b) over title + text, with exact section-ID matches ranked first."""

    def __init__(self, docs: list[Document], k1: float = 1.2, b: float = 0.75) -> None:
        self.docs = docs
        self.k1, self.b = k1, b
        # Inverted index: term -> [(doc index, term frequency)], so a query only touches docs
        # that share a term with it (the corpus has ~10^5 judgment paragraphs).
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self._len: list[int] = []
        for i, d in enumerate(docs):
            tf = Counter(_terms(d.text + " " + d.title))
            self._len.append(sum(tf.values()))
            for t, c in tf.items():
                self._postings.setdefault(t, []).append((i, c))
        self._avg = (sum(self._len) / len(docs)) if docs else 1.0
        n = len(docs)
        self._idf = {
            t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self._postings.items()
        }
        self._acts = [frozenset(d.acts) for d in docs]

    def allowed(self, i: int, acts: list[str] | None) -> bool:
        return not (acts and self._acts[i] and not self._acts[i] & set(acts))

    def rank(self, query: str, acts: list[str] | None = None) -> list[tuple[float, int]]:
        """(BM25 score, doc index) for every matching doc, best first. No exact-ID boost."""
        scores: dict[int, float] = {}
        k1, b, avg = self.k1, self.b, self._avg
        for t in set(_terms(query)):
            idf = self._idf.get(t)
            if idf is None:
                continue
            for i, c in self._postings[t]:
                norm = k1 * (1 - b + b * self._len[i] / avg)
                scores[i] = scores.get(i, 0.0) + idf * c * (k1 + 1) / (c + norm)
        wanted = set(acts) if acts else None
        ranked = [
            (s, i)
            for i, s in scores.items()
            if wanted is None or not self._acts[i] or self._acts[i] & wanted
        ]
        return sorted(ranked, key=lambda x: -x[0])

    def retrieve(
        self,
        query: str,
        k: int = 8,
        acts: list[str] | None = None,
        also: list[str] | None = None,
    ) -> ContextBundle:
        ranked = [i for _, i in self.rank(query, acts)]
        if also:  # each extra term searched on its own, then fused with the brief
            lists = [(ranked[:50], 1.0)] + [
                ([i for _, i in self.rank(t, acts)][:50], TERM_WEIGHT) for t in also
            ]
            ranked = rrf(lists)
        order = exact_first(self.docs, ranked, query, acts, self)
        return bundle([self.docs[i] for i in mix(self.docs, order, k)])


MAX_JUDGMENTS = 4  # judgment passages per bundle; the rest are statutes (proposal: S# + J#)
PER_JUDGMENT = 2  # paragraphs from any one judgment


def mix(
    docs: list[Document],
    order: list[int],
    k: int,
    max_judgments: int = MAX_JUDGMENTS,
    per_judgment: int = PER_JUDGMENT,
) -> list[int]:
    """The top `k` of `order`, keeping room for statutes.

    Judgment passages far outnumber statute passages, so without a cap they would crowd the
    statutory text out of the bundle. At most `max_judgments` judgment passages, and never
    more than half of `k` (at most `per_judgment` from one case), are kept unless there are
    too few statutes to fill `k`. Statutes come first (the RULE rests on them), each kind in
    rank order.
    """
    statutes = [i for i in order if docs[i].kind == "S"]
    judgments: list[int] = []
    per_case: Counter[str] = Counter()
    for i in order:
        if docs[i].kind != "S" and per_case[docs[i].canonical_id] < per_judgment:
            per_case[docs[i].canonical_id] += 1
            judgments.append(i)
    n_j = min(len(judgments), max(min(max_judgments, k // 2), k - len(statutes)))
    return statutes[: k - n_j] + judgments[:n_j]


EXACT_ID = re.compile(r"(?:BNSS|BNS|BSA|IPC|CrPC|IEA|IBC|CA2013|ITA|RERA|CPA):[\w()]+")


def exact_first(
    docs: list[Document],
    ranked: list[int],
    query: str,
    acts: list[str] | None,
    bm25: InMemoryRetriever,
    per_section: int = 2,
) -> list[int]:
    """Exact section-ID matches first (proposal §9.5), then `ranked` in order.

    "BNS:103" in the query also matches its sub-sections "BNS:103(1)", "BNS:103(2)", … but
    only the first `per_section` of them come first: BSA 63 has five sub-sections, and all
    five would fill most of the statute slots. The rest keep their normal rank.
    """
    exact = set(EXACT_ID.findall(query))
    hits: list[int] = []
    per_id: Counter[str] = Counter()
    for i, d in enumerate(docs):
        key = d.canonical_id if d.canonical_id in exact else d.canonical_id.split("(")[0]
        if key in exact and per_id[key] < per_section and bm25.allowed(i, acts):
            per_id[key] += 1
            hits.append(i)
    seen = set(hits)
    return hits + [i for i in ranked if i not in seen]


def bundle(docs: list[Document]) -> ContextBundle:
    """Number passages [S1], [S2] … / [J1] … in rank order."""
    passages, counters = [], {"S": 0, "J": 0}
    for d in docs:
        counters[d.kind] += 1
        passages.append(
            ContextPassage(
                ref_id=f"{d.kind}{counters[d.kind]}",
                canonical_id=d.canonical_id,
                title=d.title,
                text=d.text,
                source_url=d.source_url,
                para=d.para,
            )
        )
    return ContextBundle(passages=passages)


def load_documents(path: str | Path) -> list[Document]:
    """Load a JSONL corpus: one `Document` per line, blank lines ignored."""
    lines = Path(path).read_text("utf-8").splitlines()
    return [Document.model_validate_json(line) for line in lines if line.strip()]
