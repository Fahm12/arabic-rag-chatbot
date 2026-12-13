"""Retrieval evaluation: hit@1, hit@3, MRR and term coverage on a golden set.

Run it after changing chunking, normalization or scoring weights:

    python eval/run_eval.py

Every question maps to the document and section that should answer it, so the
numbers show the effect of a change instead of relying on "it looks better".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import Settings
from rag.pipeline import RAGPipeline

QUESTIONS_PATH = Path(__file__).with_name("questions.jsonl")


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            items.append(json.loads(line))
    return items


def evaluate(pipeline: RAGPipeline, questions: list[dict], top_k: int = 3) -> dict:
    hit1 = hit3 = term_hit = 0
    reciprocal_rank = 0.0
    rows = []
    for item in questions:
        hits = pipeline.retrieve(item["question"], top_k=top_k)
        headings = [hit.chunk.heading for hit in hits]
        rank = None
        for position, hit in enumerate(hits, start=1):
            if hit.chunk.heading == item["expected_heading"] and hit.chunk.doc_id == item["expected_doc"]:
                rank = position
                break
        if rank == 1:
            hit1 += 1
        if rank:
            hit3 += 1
            reciprocal_rank += 1.0 / rank
        joined = " ".join(hit.chunk.text for hit in hits)
        terms_found = all(term in joined for term in item.get("expected_terms", []))
        if terms_found:
            term_hit += 1
        rows.append(
            {
                "id": item["id"],
                "question": item["question"],
                "rank": rank,
                "top_heading": headings[0] if headings else "-",
                "terms": terms_found,
            }
        )
    total = len(questions)
    return {
        "total": total,
        "hit1": hit1 / total,
        "hit3": hit3 / total,
        "mrr": reciprocal_rank / total,
        "term_coverage": term_hit / total,
        "rows": rows,
    }


def main() -> int:
    settings = Settings.from_env()
    pipeline = RAGPipeline.from_settings(settings)
    questions = load_questions()
    results = evaluate(pipeline, questions, top_k=settings.top_k)

    print(f"chunks={len(pipeline.retriever.chunks)}  questions={results['total']}\n")
    print(f"{'id':<5}{'rank':<6}{'terms':<7}question")
    for row in results["rows"]:
        rank = row["rank"] if row["rank"] else "-"
        print(f"{row['id']:<5}{str(rank):<6}{'ok' if row['terms'] else 'MISS':<7}{row['question']}")
    print()
    print(f"hit@1          {results['hit1']:.0%}")
    print(f"hit@3          {results['hit3']:.0%}")
    print(f"MRR            {results['mrr']:.3f}")
    print(f"term coverage  {results['term_coverage']:.0%}")
    return 0 if results["hit3"] >= 0.9 else 1


if __name__ == "__main__":
    sys.exit(main())
