"""Retrieval eval (proposal §11 ⑤): Recall@k and MRR on eval/retrieval_dev.jsonl.

The dev set is ENGINEERING-WRITTEN (plain-language queries → the section a lawyer would expect),
not SME gold. Use it to compare retrievers, not as a release gate. A hit is any retrieved
section or sub-section of an expected section ("BNS:318" matches "BNS:318(4)").

Run: python -m eval.run_retrieval [--retriever bm25|hybrid] [--k 10]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from nyaya.retrieval.memory import Retriever

ROOT = Path(__file__).resolve().parent.parent


def section_of(cid: str) -> str:
    return cid.split("(")[0]


def evaluate(retriever: Retriever, cases: list[dict[str, object]], k: int) -> dict[str, object]:
    hits, rr, rows = 0, 0.0, []
    for c in cases:
        expected = set(c["expected"])  # type: ignore[call-overload]
        ctx = retriever.retrieve(str(c["query"]), k=k, acts=list(c["acts"]))  # type: ignore[call-overload]
        got = [section_of(p.canonical_id) for p in ctx.passages]
        rank = next((i + 1 for i, s in enumerate(got) if s in expected), None)
        hits += rank is not None
        rr += 1 / rank if rank else 0.0
        rows.append({"id": c["id"], "rank": rank, "top3": got[:3]})
    n = len(cases)
    return {"recall": hits / n, "mrr": rr / n, "n": n, "rows": rows}


def load_cases(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retriever", choices=["bm25", "hybrid"], default="bm25")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--cases", type=Path, default=ROOT / "eval/retrieval_dev.jsonl")
    ap.add_argument("--corpus", type=Path, nargs="+", default=[ROOT / "data/corpus/acts.jsonl"])
    args = ap.parse_args()

    from nyaya.retrieval.memory import InMemoryRetriever, load_documents

    docs = [d for path in args.corpus for d in load_documents(path)]
    retriever: Retriever
    if args.retriever == "bm25":
        retriever = InMemoryRetriever(docs)
    else:
        from nyaya.retrieval.hybrid import HybridRetriever

        retriever = HybridRetriever.from_store(docs, args.corpus[0].parent)
    res = evaluate(retriever, load_cases(args.cases), args.k)
    for r in res["rows"]:  # type: ignore[attr-defined]
        print(f"{r['id']}  rank={r['rank'] or '-':>2}  top3={r['top3']}")
    print(
        f"\n{args.retriever}: Recall@{args.k} = {res['recall']:.2f}   MRR = {res['mrr']:.2f}   (n={res['n']})"
    )


if __name__ == "__main__":
    main()
