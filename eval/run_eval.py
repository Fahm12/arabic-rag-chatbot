"""Full evaluation suite: retrieval, answer quality, faithfulness, abstention.

    python eval/run_eval.py                # human-readable summary
    python eval/run_eval.py --json         # also writes reports/eval_summary.json

The question set is ``eval/questions.jsonl``: 54 answerable questions whose gold
section and gold facts are written down, plus 10 questions the corpus cannot
answer. Everything runs against the extractive answerer, so the numbers need no
API key and never drift between machines.

What each number means is documented in ``eval/README.md``.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from eval.dataset import label_errors, load_questions, section_counts
from eval.metrics import (
    first_rank,
    is_abstention,
    mean_reciprocal_rank,
    percentile,
    precision_at_k,
    recall_at_k,
    sentence_support,
    terms_present,
    unsupported_numbers,
)
from rag.config import Settings
from rag.pipeline import RAGPipeline

REPORTS_DIR = PROJECT_ROOT / "reports"
TOP_K = 4


def evaluate(pipeline: RAGPipeline, questions, top_k: int = TOP_K) -> dict:
    counts = section_counts(pipeline.retriever.chunks)
    rows: list[dict] = []
    for item in questions:
        started = time.perf_counter()
        hits = pipeline.retrieve(item.question, top_k=top_k)
        answer = pipeline.answer(item.question, top_k=top_k)
        latency_ms = (time.perf_counter() - started) * 1000
        context_texts = [hit.chunk.text for hit in hits]
        top = answer.sources[0] if answer.sources else None
        abstained = is_abstention(answer.text, answer.sources)

        row = {
            "id": item.id,
            "category": item.category,
            "answerable": item.answerable,
            "question": item.question,
            "top_source": f"{top.doc_id} › {top.heading}" if top else "-",
            "latency_ms": round(latency_ms, 1),
            "abstained": abstained,
        }

        if item.answerable:
            gold_key = (item.expected_doc, item.expected_heading)
            rank = first_rank(hits, *gold_key)
            support_ratio, unsupported = sentence_support(answer.text, context_texts)
            bad_numbers = unsupported_numbers(answer.text, context_texts)
            row.update(
                {
                    "rank": rank,
                    "hit1": rank == 1,
                    "hit3": rank is not None and rank <= 3,
                    "hit5": rank is not None and rank <= 5,
                    "rr": 1.0 / rank if rank else 0.0,
                    "recall": recall_at_k(hits, *gold_key, counts[gold_key], top_k),
                    "precision": precision_at_k(hits, *gold_key, top_k),
                    "terms": terms_present(answer.text, item.expected_terms),
                    "citation_ok": bool(top and (top.doc_id, top.heading) == gold_key),
                    "support_ratio": round(support_ratio, 3),
                    "unsupported_sentences": len(unsupported),
                    "unsupported_numbers": len(bad_numbers),
                }
            )
        rows.append(row)

    answerable = [row for row in rows if row["answerable"]]
    negative = [row for row in rows if not row["answerable"]]
    by_category: dict[str, list[dict]] = defaultdict(list)
    for row in answerable:
        by_category[row["category"]].append(row)

    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "corpus": {
            "documents": len({chunk.doc_id for chunk in pipeline.retriever.chunks}),
            "chunks": len(pipeline.retriever.chunks),
            "questions": len(rows),
            "answerable": len(answerable),
            "unanswerable": len(negative),
        },
        "retrieval": {
            "hit@1": round(sum(r["hit1"] for r in answerable) / len(answerable), 4),
            "hit@3": round(sum(r["hit3"] for r in answerable) / len(answerable), 4),
            "hit@5": round(sum(r["hit5"] for r in answerable) / len(answerable), 4),
            "mrr": round(mean_reciprocal_rank(r["rank"] for r in answerable), 4),
            f"recall@{TOP_K}": round(sum(r["recall"] for r in answerable) / len(answerable), 4),
            f"precision@{TOP_K}": round(sum(r["precision"] for r in answerable) / len(answerable), 4),
        },
        "answers": {
            "term_coverage": round(sum(r["terms"] for r in answerable) / len(answerable), 4),
            "citation_accuracy": round(sum(r["citation_ok"] for r in answerable) / len(answerable), 4),
            "sentence_support": round(sum(r["support_ratio"] for r in answerable) / len(answerable), 4),
            "unsupported_sentences": sum(r["unsupported_sentences"] for r in answerable),
            "unsupported_numbers": sum(r["unsupported_numbers"] for r in answerable),
            "false_abstentions": sum(1 for r in answerable if r["abstained"]),
        },
        "abstention": {
            "questions": len(negative),
            "correct": sum(1 for r in negative if r["abstained"]),
            "rate": round(sum(1 for r in negative if r["abstained"]) / len(negative), 4)
            if negative
            else None,
        },
        "latency_ms": {
            "median": round(percentile([r["latency_ms"] for r in rows], 0.5), 1),
            "p95": round(percentile([r["latency_ms"] for r in rows], 0.95), 1),
        },
        "by_category": {
            category: {
                "questions": len(items),
                "hit@1": round(sum(r["hit1"] for r in items) / len(items), 3),
                "term_coverage": round(sum(r["terms"] for r in items) / len(items), 3),
            }
            for category, items in sorted(by_category.items())
        },
        "failures": [
            {
                "id": r["id"],
                "question": r["question"],
                "why": "retrieval miss"
                if r["rank"] is None
                else ("wrong facts" if not r["terms"] else "wrong citation"),
                "top_source": r["top_source"],
            }
            for r in answerable
            if not (r["terms"] and r["citation_ok"])
        ],
    }
    return {"summary": summary, "rows": rows}


def markdown_table(summary: dict) -> str:
    retrieval, answers = summary["retrieval"], summary["answers"]
    abstention = summary["abstention"]
    lines = [
        "| Metric | Value |",
        "| --- | --- |",
        f"| questions (answerable / unanswerable) | {summary['corpus']['answerable']} / {summary['corpus']['unanswerable']} |",
        f"| chunks in corpus | {summary['corpus']['chunks']} |",
        f"| hit@1 | {retrieval['hit@1']:.0%} |",
        f"| hit@3 | {retrieval['hit@3']:.0%} |",
        f"| hit@5 | {retrieval['hit@5']:.0%} |",
        f"| MRR | {retrieval['mrr']:.3f} |",
        f"| recall@{TOP_K} | {retrieval[f'recall@{TOP_K}']:.0%} |",
        f"| precision@{TOP_K} | {retrieval[f'precision@{TOP_K}']:.0%} |",
        f"| answer term coverage | {answers['term_coverage']:.0%} |",
        f"| citation accuracy | {answers['citation_accuracy']:.0%} |",
        f"| answer sentences supported by cited text | {answers['sentence_support']:.1%} |",
        f"| unsupported numbers in answers | {answers['unsupported_numbers']} |",
        f"| correct abstentions (unanswerable) | {abstention['correct']}/{abstention['questions']} |",
        f"| false abstentions (answerable) | {answers['false_abstentions']} |",
        f"| median latency | {summary['latency_ms']['median']:.0f} ms |",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="write reports/eval_summary.json")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args()

    settings = Settings.from_env()
    pipeline = RAGPipeline.from_settings(settings)
    questions = load_questions()

    errors = label_errors(questions, pipeline.retriever.chunks)
    if errors:
        print("Label check failed; fix these before trusting any number:", file=sys.stderr)
        for error in errors:
            print("  -", error, file=sys.stderr)
        return 2

    result = evaluate(pipeline, questions, top_k=args.top_k)
    summary = result["summary"]

    print(f"corpus: {summary['corpus']}")
    print(markdown_table(summary))
    print("\nper category:")
    for category, stats in summary["by_category"].items():
        print(f"  {category:<12} n={stats['questions']:<3} hit@1={stats['hit@1']:.0%}  terms={stats['term_coverage']:.0%}")
    if summary["failures"]:
        print("\nfailures:")
        for failure in summary["failures"]:
            print(f"  {failure['id']:<5} {failure['why']:<15} {failure['question'][:60]}")

    REPORTS_DIR.mkdir(exist_ok=True)
    if args.json:
        (REPORTS_DIR / "eval_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\nwrote {REPORTS_DIR / 'eval_summary.json'}")

    with (REPORTS_DIR / "eval_details.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result["rows"][0].keys()))
        writer.writeheader()
        writer.writerows(result["rows"])
    (REPORTS_DIR / "eval_summary.md").write_text(markdown_table(summary) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
