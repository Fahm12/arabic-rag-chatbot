"""What does refusing to answer cost, and what does it buy?

The pipeline can decline when the best passage is a weak match. The thresholds
are two numbers (vocabulary coverage of the question, and the BM25 score), and
picking them is a trade: every refusal that catches an unanswerable question is
a refusal that could also have hit a real one.

    python eval/abstention_curve.py

Writes ``reports/abstention_curve.csv`` and prints the table used in the README.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from eval.dataset import load_questions
from eval.metrics import is_abstention, terms_present
from rag.config import Settings
from rag.pipeline import RAGPipeline

# Two families of rule: refuse on low vocabulary coverage, or on a low BM25
# score. Each row is one shipped setting.
GRID = [(c, 0.0) for c in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6)] + [
    (0.0, 1.5),
    (0.0, 2.0),
    (0.0, 3.0),
]


def evaluate_config(retriever, base: Settings, coverage: float, bm25: float, questions) -> dict:
    settings = Settings(**{**base.__dict__, "abstain_coverage": coverage, "abstain_bm25": bm25})
    pipeline = RAGPipeline(retriever, settings)
    answered = refused = wrong = 0
    neg_refused = 0
    negatives = 0
    for item in questions:
        answer = pipeline.answer(item.question)
        refused_here = is_abstention(answer.text, answer.sources)
        if item.answerable:
            if refused_here:
                refused += 1
            else:
                answered += 1
                if not terms_present(answer.text, item.expected_terms):
                    wrong += 1
        else:
            negatives += 1
            neg_refused += refused_here
    return {
        "coverage_threshold": coverage,
        "bm25_threshold": bm25,
        "unanswerable_refused": neg_refused,
        "unanswerable_total": negatives,
        "answerable_refused": refused,
        "answerable_answered": answered,
        "answerable_wrong_when_answered": wrong,
    }


def main() -> int:
    base = Settings.from_env()
    pipeline = RAGPipeline.from_settings(base)
    questions = load_questions()
    rows = [
        evaluate_config(pipeline.retriever, base, coverage, bm25, questions)
        for coverage, bm25 in GRID
    ]
    header = (
        f"{'coverage':<9}{'bm25':<7}{'refused (unanswerable)':<24}"
        f"{'refused (answerable)':<22}{'wrong but answered':<20}"
    )
    print(header)
    for row in rows:
        print(
            f"{row['coverage_threshold']:<9.1f}{row['bm25_threshold']:<7.1f}"
            f"{str(row['unanswerable_refused']) + '/' + str(row['unanswerable_total']):<24}"
            f"{row['answerable_refused']:<22}"
            f"{row['answerable_wrong_when_answered']:<20}"
        )
    out = PROJECT_ROOT / "reports" / "abstention_curve.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
