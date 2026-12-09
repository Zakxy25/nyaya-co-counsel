"""Hybrid retrieval (proposal §9.5): BM25 + dense embeddings, fused with Reciprocal Rank Fusion.

- Dense side: bge-m3 embeddings (the model the proposal names) served by a local Ollama.
- Index: a normalised float32 matrix saved next to the corpus (`<corpus>.<model>.npz`), with
  the corpus SHA-256 so a stale index is detected. Exact cosine search over a few thousand
  sections needs no vector database; `DenseIndex` is the seam where Qdrant plugs in later.
- Fusion: RRF over the two ranked lists, then exact section-ID matches are put first, as in
  the BM25-only retriever.

Build the index:  python -m nyaya.retrieval.hybrid  [--corpus data/corpus/acts.jsonl]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.request
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt

from nyaya.common.schemas import ContextBundle
from nyaya.retrieval.memory import (
    TERM_WEIGHT,
    Document,
    InMemoryRetriever,
    bundle,
    exact_first,
    load_documents,
    mix,
    rrf,
)

Matrix = npt.NDArray[np.float32]
_PLACEHOLDER = re.compile(r"\{\{[A-Z_]+_\d+\}\}")


class Embedder(Protocol):
    model: str

    def embed(self, texts: list[str]) -> Matrix:
        """Unit-normalised embeddings, one row per text."""
        ...


class OllamaEmbedder:
    """Embeddings from a local Ollama server (`/api/embed`)."""

    def __init__(
        self, model: str = "bge-m3", base_url: str = "http://localhost:11434", timeout: float = 300
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def embed(self, texts: list[str]) -> Matrix:
        payload = {"model": self.model, "input": texts, "truncate": True}
        req = urllib.request.Request(
            f"{self.base_url}/api/embed",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            body = json.loads(r.read())
        return normalise(np.asarray(body["embeddings"], dtype=np.float32))


def normalise(m: Matrix) -> Matrix:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return (m / np.where(norms == 0, 1, norms)).astype(np.float32)


def doc_text(d: Document) -> str:
    return f"{d.title}\n{d.text}"


def query_text(query: str) -> str:
    """Placeholder tokens carry no meaning for the embedding model; drop them."""
    return " ".join(_PLACEHOLDER.sub(" ", query).split())


def doc_key(d: Document) -> str:
    """Fingerprint of exactly what is embedded; a changed passage gets a new key."""
    return hashlib.sha1(doc_text(d).encode()).hexdigest()


class EmbeddingStore:
    """All embeddings for one model, keyed by `doc_key`, stored as float16.

    One store serves every corpus (acts, judgments, both), so a rebuild embeds only passages
    that are new or changed, and an interrupted build resumes where it stopped.
    """

    def __init__(self, path: Path, model: str) -> None:
        self.path, self.model = path, model
        self.keys: list[str] = []
        self.vectors: npt.NDArray[np.float16] = np.zeros((0, 0), np.float16)
        if path.exists():
            z = np.load(path)
            if str(z["model"]) != model:
                raise StaleIndexError(f"{path} holds {z['model']} embeddings, not {model}")
            self.keys = [str(k) for k in z["keys"]]
            self.vectors = z["vectors"]
        self._row = {k: i for i, k in enumerate(self.keys)}

    @staticmethod
    def path_for(corpus_dir: Path, model: str) -> Path:
        return corpus_dir / f"embeddings.{model.replace(':', '-')}.npz"

    def missing(self, docs: list[Document]) -> list[Document]:
        seen: set[str] = set()
        out = []
        for d in docs:
            k = doc_key(d)
            if k not in self._row and k not in seen:
                seen.add(k)
                out.append(d)
        return out

    def add(self, docs: list[Document], vectors: Matrix) -> None:
        new = vectors.astype(np.float16)
        self.vectors = new if not self.keys else np.vstack([self.vectors, new])
        for d in docs:
            self._row[doc_key(d)] = len(self.keys)
            self.keys.append(doc_key(d))

    def save(self) -> None:
        tmp = self.path.with_name(self.path.stem + ".tmp.npz")
        np.savez(tmp, keys=np.array(self.keys), vectors=self.vectors, model=np.array(self.model))
        tmp.replace(self.path)

    def matrix_for(self, docs: list[Document]) -> npt.NDArray[np.float16]:
        rows = [self._row.get(doc_key(d), -1) for d in docs]
        missing = sum(r < 0 for r in rows)
        if missing:
            raise StaleIndexError(f"{missing} of {len(docs)} passages have no embedding yet")
        return self.vectors[np.array(rows, dtype=np.int64)] if rows else self.vectors[:0]


def embed_corpus(
    docs: list[Document],
    store: EmbeddingStore,
    embedder: Embedder,
    batch: int = 32,
    save_every: int = 50,
    progress: bool = False,
) -> int:
    todo = store.missing(docs)
    for n, i in enumerate(range(0, len(todo), batch), 1):
        chunk = todo[i : i + batch]
        store.add(chunk, embedder.embed([doc_text(d) for d in chunk]))
        if n % save_every == 0:
            store.save()
            if progress:
                print(f"  {min(i + batch, len(todo))}/{len(todo)} embedded", flush=True)
    store.save()
    return len(todo)


class DenseIndex:
    """Embeddings for one corpus, in corpus order (float16; scored in float32 blocks)."""

    def __init__(self, vectors: npt.NDArray[np.float16]) -> None:
        self.vectors = vectors

    def scores(self, q: Matrix, block: int = 16384) -> npt.NDArray[np.float32]:
        qv = q.reshape(-1).astype(np.float32)
        out = np.empty(len(self.vectors), np.float32)
        for i in range(0, len(self.vectors), block):
            out[i : i + block] = self.vectors[i : i + block].astype(np.float32) @ qv
        return out


class StaleIndexError(RuntimeError):
    pass


class HybridRetriever:
    """BM25 + dense, fused by RRF; exact section-ID matches first."""

    def __init__(
        self,
        docs: list[Document],
        index: DenseIndex,
        embedder: Embedder,
        depth: int = 50,
        rrf_k: int = 60,
    ) -> None:
        if len(index.vectors) != len(docs):
            raise StaleIndexError("dense index does not match the corpus; rebuild it")
        self.docs = docs
        self.bm25 = InMemoryRetriever(docs)
        self.index, self.embedder = index, embedder
        self.depth, self.rrf_k = depth, rrf_k

    @classmethod
    def from_store(
        cls, docs: list[Document], corpus_dir: Path, embedder: Embedder | None = None
    ) -> HybridRetriever:
        embedder = embedder or OllamaEmbedder()
        path = EmbeddingStore.path_for(corpus_dir, embedder.model)
        if not path.exists():
            raise StaleIndexError(f"no embeddings at {path}; build them first")
        store = EmbeddingStore(path, embedder.model)
        return cls(docs, DenseIndex(store.matrix_for(docs)), embedder)

    def dense_rank(self, query: str, acts: list[str] | None) -> list[int]:
        return self._dense_ranks([query], acts)[0]

    def _dense_ranks(self, queries: list[str], acts: list[str] | None) -> list[list[int]]:
        """One ranking per query; all queries embedded in one call."""
        vectors = self.embedder.embed([query_text(q) for q in queries])
        out = []
        for v in vectors:
            order = np.argsort(-self.index.scores(v[None, :]))
            out.append([int(i) for i in order if self.bm25.allowed(int(i), acts)])
        return out

    def _top_per_kind(self, ranked: list[int]) -> list[list[int]]:
        """The first `depth` of each kind, so statutes are not lost among judgments."""
        out: dict[str, list[int]] = {}
        for i in ranked:
            lst = out.setdefault(self.docs[i].kind, [])
            if len(lst) < self.depth:
                lst.append(i)
            if len(out) == 2 and all(len(v) >= self.depth for v in out.values()):
                break
        return list(out.values())

    def retrieve(
        self,
        query: str,
        k: int = 8,
        acts: list[str] | None = None,
        also: list[str] | None = None,
    ) -> ContextBundle:
        """`also`: extra short queries (e.g. legal terms from the rewriter). Each is searched
        on its own and fused in with weight `TERM_WEIGHT`, so a short term is not drowned out
        by a long brief."""
        queries = [query, *(also or [])]
        dense = self._dense_ranks(queries, acts)
        weighted: list[tuple[list[int], float]] = []
        for n, (q, d) in enumerate(zip(queries, dense, strict=True)):
            weight = 1.0 if n == 0 else TERM_WEIGHT
            lexical = [i for _, i in self.bm25.rank(q, acts)]
            weighted += [(r, weight) for r in self._top_per_kind(lexical) + self._top_per_kind(d)]
        ranked = rrf(weighted, self.rrf_k)
        order = exact_first(self.docs, ranked, query, acts, self.bm25)
        return bundle([self.docs[i] for i in mix(self.docs, order, k)])


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    ap = argparse.ArgumentParser(description="Embed corpus passages that have no embedding yet.")
    ap.add_argument("corpora", type=Path, nargs="*", default=[root / "data/corpus/acts.jsonl"])
    ap.add_argument("--model", default="bge-m3")
    ap.add_argument("--base-url", default="http://localhost:11434")
    args = ap.parse_args()
    embedder = OllamaEmbedder(args.model, args.base_url)
    store = EmbeddingStore(EmbeddingStore.path_for(args.corpora[0].parent, args.model), args.model)
    for corpus in args.corpora:
        docs = load_documents(corpus)
        n = embed_corpus(docs, store, embedder, progress=True)
        print(f"{corpus.name}: {len(docs)} passages, {n} newly embedded -> {store.path}")


if __name__ == "__main__":
    main()
