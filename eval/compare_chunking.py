"""Is sentence-aware chunking worth it, and at what chunk size?

    python eval/compare_chunking.py

Swaps only the chunker: same documents, same TF-IDF + BM25 + RRF retriever, same
questions. The fixed-size rows are a naive baseline (character windows with no
sentence or heading logic) so the comparison is not self-congratulatory.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from eval.dataset import load_questions
from eval.harness import answer_metrics, build_chunks, load_docs, ranking_metrics, retriever_from_chunks
from rag.config import Settings

CONFIGS = [
    ("fixed", 150, 0),
    ("fixed", 250, 0),
    ("fixed", 300, 0),
    ("fixed", 600, 0),
    ("fixed", 900, 0),
    ("fixed", 1200, 0),
    ("sentences", 150, 0),
    ("sentences", 250, 0),
    ("sentences", 300, 0),
    ("sentences", 450, 1),
    ("sentences", 600, 1),
    ("sentences", 900, 1),
    ("sentences", 1200, 1),
]


def main() -> int:
    settings = Settings.from_env()
    docs = load_docs()
    questions = load_questions()
    rows = []
    for mode, max_chars, overlap in CONFIGS:
        chunks = build_chunks(docs, mode, max_chars, overlap)
        retriever = retriever_from_chunks(chunks)
        # BM25-only keeps the chunker comparison free of the vector branch; the
        # shipped hybrid is measured next to it.
        metrics = ranking_metrics(
            retriever,
            questions,
            lambda q, k: [(retriever.chunks[i], score) for i, score in retriever.search_bm25(q, k=k)],
            k=4,
        )
        hybrid = ranking_metrics(
            retriever, questions, lambda q, k: [(hit.chunk, hit.score) for hit in retriever.search(q, k=k)], k=4
        )
        answers = answer_metrics(retriever, questions, settings, k=4)
        rows.append(
            {
                "chunker": mode,
                "max_chars": max_chars,
                "overlap": overlap,
                "chunks": len(chunks),
                "avg_chars": round(sum(len(c.text) for c in chunks) / len(chunks)),
                "bm25_hit@1": metrics["hit@1"],
                "bm25_hit@3": metrics["hit@3"],
                "bm25_mrr": metrics["mrr"],
                "hybrid_hit@1": hybrid["hit@1"],
                "hybrid_hit@3": hybrid["hit@3"],
                "hybrid_mrr": hybrid["mrr"],
                "term_coverage": answers["term_coverage"],
                "citation_accuracy": answers["citation_accuracy"],
            }
        )

    header = f"{'chunker':<10}{'chars':<7}{'ovl':<5}{'chunks':<8}{'avg':<6}{'bm25@1':<8}{'bm25@3':<8}{'hyb@1':<7}{'hyb@3':<7}{'MRR':<7}{'terms':<7}{'cite':<6}"
    print(header)
    for row in rows:
        print(
            f"{row['chunker']:<10}{row['max_chars']:<7}{row['overlap']:<5}{row['chunks']:<8}{row['avg_chars']:<6}"
            f"{row['bm25_hit@1']:<8.2f}{row['bm25_hit@3']:<8.2f}{row['hybrid_hit@1']:<7.2f}"
            f"{row['hybrid_hit@3']:<7.2f}{row['hybrid_mrr']:<7.3f}{row['term_coverage']:<7.2f}"
            f"{row['citation_accuracy']:<6.2f}"
        )

    out = PROJECT_ROOT / "reports" / "chunking_comparison.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
