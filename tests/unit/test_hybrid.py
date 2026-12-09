"""Hybrid retrieval with a fake embedder (no Ollama needed)."""

from pathlib import Path

import numpy as np
import pytest

from conftest import FIXTURE_DOCS
from nyaya.retrieval.hybrid import (
    DenseIndex,
    EmbeddingStore,
    HybridRetriever,
    Matrix,
    StaleIndexError,
    embed_corpus,
    normalise,
    query_text,
)
from nyaya.retrieval.memory import Document

# Three "meaning" axes: cheating/property, inherent powers/quash, judgment on civil disputes.
AXES = {"cheat": 0, "property": 0, "deceiv": 0, "quash": 1, "inherent": 1, "civil": 2}


class FakeEmbedder:
    model = "fake"

    def __init__(self) -> None:
        self.seen: list[str] = []

    def embed(self, texts: list[str]) -> Matrix:
        self.seen += texts
        rows = []
        for t in texts:
            v = np.full(3, 0.01, dtype=np.float32)
            for word, axis in AXES.items():
                v[axis] += t.lower().count(word)
            rows.append(v)
        return normalise(np.vstack(rows))


def make(
    docs: list[Document] = FIXTURE_DOCS, tmp: Path = Path("/nonexistent")
) -> tuple[HybridRetriever, FakeEmbedder]:
    emb = FakeEmbedder()
    store = EmbeddingStore(tmp / "e.npz", emb.model)
    store.add(docs, emb.embed([f"{d.title}\n{d.text}" for d in docs]))
    return HybridRetriever(docs, DenseIndex(store.matrix_for(docs)), emb), emb


def test_meaning_match_without_shared_keywords() -> None:
    h, _ = make()
    # No BM25 overlap with "inherent powers … abuse of process", but the meaning axis matches.
    ctx = h.retrieve("Can the High Court quash these proceedings?", k=2, acts=["BNSS"])
    assert ctx.passages[0].canonical_id == "BNSS:528"


def test_exact_section_ids_come_first_and_acts_filter_applies() -> None:
    h, _ = make()
    ctx = h.retrieve("cheating property BNSS:528", k=3, acts=["BNS", "BNSS"])
    assert ctx.passages[0].canonical_id == "BNSS:528"
    statutes = [p for p in ctx.passages if p.ref_id.startswith("S")]
    assert all(p.canonical_id.split(":")[0] in {"BNS", "BNSS"} for p in statutes)
    # one of three slots goes to a judgment; statutes keep the rest
    assert [p.ref_id for p in ctx.passages] == ["S1", "S2", "J1"]


def test_placeholders_are_not_sent_to_the_embedder() -> None:
    h, emb = make()
    h.retrieve("{{PERSON_1}} cheated {{ORGANIZATION_1}}", k=1)
    assert emb.seen[-1] == "cheated"
    assert query_text("{{IN_PAN_1}} x  y") == "x y"


def test_index_must_match_corpus() -> None:
    _, emb = make()
    vectors = emb.embed(["a", "b"]).astype(np.float16)
    with pytest.raises(StaleIndexError):
        HybridRetriever(FIXTURE_DOCS, DenseIndex(vectors), emb)


def test_store_embeds_only_new_passages_and_detects_changes(tmp_path: Path) -> None:
    emb = FakeEmbedder()
    store = EmbeddingStore(EmbeddingStore.path_for(tmp_path, emb.model), emb.model)
    assert embed_corpus(FIXTURE_DOCS[:3], store, emb, batch=2) == 3
    assert embed_corpus(FIXTURE_DOCS, store, emb, batch=2) == 2  # only the 2 new ones

    reloaded = EmbeddingStore(store.path, emb.model)
    h = HybridRetriever.from_store(FIXTURE_DOCS, tmp_path, emb)
    assert np.allclose(h.index.vectors, reloaded.matrix_for(FIXTURE_DOCS))

    changed = [FIXTURE_DOCS[0].model_copy(update={"text": "amended text"}), *FIXTURE_DOCS[1:]]
    with pytest.raises(StaleIndexError, match="1 of 5 passages"):
        HybridRetriever.from_store(changed, tmp_path, emb)
    with pytest.raises(StaleIndexError):
        EmbeddingStore(store.path, "another-model")


def test_mix_caps_judgments_and_puts_statutes_first():
    from nyaya.retrieval.memory import Document, mix

    def doc(cid: str, kind: str) -> Document:
        return Document(canonical_id=cid, kind=kind, title=cid, text=cid)

    docs = [doc(f"SC:{n // 3}", "J") for n in range(12)] + [doc(f"BNS:{n}", "S") for n in range(6)]
    order = list(range(18))  # every judgment outranks every statute
    picked = mix(docs, order, k=8)
    kinds = [docs[i].kind for i in picked]
    assert kinds == ["S"] * 4 + ["J"] * 4  # statutes first, each kind in rank order
    assert picked[:4] == [12, 13, 14, 15] and picked[4:] == sorted(picked[4:])
    cases = [docs[i].canonical_id for i in picked if docs[i].kind == "J"]
    assert all(cases.count(c) <= 2 for c in cases)
    only_judgments = mix(docs[:12], list(range(12)), k=8)  # no statutes: fill with judgments
    assert len(only_judgments) == 8


def test_exact_match_brings_at_most_two_sub_sections_first() -> None:
    from nyaya.retrieval.memory import Document, InMemoryRetriever, exact_first

    docs = [
        Document(canonical_id=f"BSA:63({n})", kind="S", acts=["BSA"], title="t", text="x")
        for n in range(1, 6)
    ]
    order = exact_first(docs, [4, 3, 2, 1, 0], "BSA:63", None, InMemoryRetriever(docs))
    assert order[:2] == [0, 1] and order[2:] == [4, 3, 2]
