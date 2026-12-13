"""Which retriever earns its place: vectors, BM25, or the fusion?

    python eval/compare_retrievers.py

Same chunks, same questions, only the ranking changes. The fusion weight is the
knob: Reciprocal Rank Fusion with equal weights is the textbook default, and on
this corpus it is measurably worse than BM25 alone, which is why the shipped
weight is 0.5.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from eval.dataset import load_questions
from eval.harness import load_docs, ranking_metrics, retriever_from_chunks
from rag.chunking import chunk_markdown
from rag.index import RRF_K

CANDIDATES = 12
VECTOR_WEIGHTS = (1.0, 0.75, 0.5, 0.25)


def fused(retriever, query: str, vector_weight: float, k: int = 4):
    """RRF over the vector and BM25 rankings, with the vector branch weighted."""
    vector_hits = retriever.search_vector(query, k=CANDIDATES)
    bm25_hits = retriever.search_bm25(query, k=CANDIDATES)
    scores: dict[int, float] = {}
    for rank, (index, _score) in enumerate(vector_hits, start=1):
        scores[index] = scores.get(index, 0.0) + vector_weight / (RRF_K + rank)
    for rank, (index, _score) in enumerate(bm25_hits, start=1):
        scores[index] = scores.get(index, 0.0) + 1.0 / (RRF_K + rank)
    ordered = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:k]
    return [(retriever.chunks[index], score) for index, score in ordered]


def main() -> int:
    docs = load_docs()
    questions = load_questions()
    chunks = []
    for doc_id, title, text in docs:
        chunks.extend(chunk_markdown(text, doc_id=doc_id, doc_title=title))
    retriever = retriever_from_chunks(chunks)

    rows = []
    for label, scorer in [
        ("vector only", lambda q, k: [(retriever.chunks[i], s) for i, s in retriever.search_vector(q, k=CANDIDATES)]),
        ("bm25 only", lambda q, k: [(retriever.chunks[i], s) for i, s in retriever.search_bm25(q, k=CANDIDATES)]),
    ]:
        rows.append({"retriever": label, **ranking_metrics(retriever, questions, scorer)})
    for weight in VECTOR_WEIGHTS:
        label = f"rrf vector_weight={weight}"
        rows.append(
            {
                "retriever": label,
                **ranking_metrics(retriever, questions, lambda q, k, w=weight: fused(retriever, q, w, k)),
            }
        )

    print(f"{'retriever':<26}{'hit@1':<8}{'hit@3':<8}{'MRR':<8}")
    for row in rows:
        print(f"{row['retriever']:<26}{row['hit@1']:<8.3f}{row['hit@3']:<8.3f}{row['mrr']:<8.3f}")

    out = PROJECT_ROOT / "reports" / "retriever_comparison.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
