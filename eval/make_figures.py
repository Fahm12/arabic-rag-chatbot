"""Draw the two figures the README shows, from the CSVs the sweeps write.

    python eval/compare_chunking.py && python eval/compare_retrievers.py
    python eval/make_figures.py

Kept separate from the measurement scripts so the numbers are produced first and
the drawing cannot change them.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS = PROJECT_ROOT / "reports"
FIGURES = PROJECT_ROOT / "docs" / "figures"


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def chunking_figure() -> Path:
    rows = read_csv(REPORTS / "chunking_comparison.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for mode, color, label in (("fixed", "#c44e52", "character windows"), ("sentences", "#2f6f9f", "sentence-aware")):
        series = sorted((r for r in rows if r["chunker"] == mode), key=lambda r: int(r["max_chars"]))
        sizes = [int(r["max_chars"]) for r in series]
        axes[0].plot(sizes, [float(r["hybrid_hit@1"]) for r in series], marker="o", color=color, label=label)
        axes[1].plot(sizes, [float(r["hybrid_mrr"]) for r in series], marker="o", color=color, label=label)
    axes[0].set_title("hit@1 by chunk budget")
    axes[1].set_title("MRR by chunk budget")
    for axis in axes:
        axis.set_xlabel("max characters per chunk")
        axis.set_ylim(0.6, 1.0)
        axis.grid(alpha=0.3)
        axis.legend()
    axes[0].set_ylabel("hit@1")
    axes[1].set_ylabel("MRR")
    fig.tight_layout()
    out = FIGURES / "chunking_comparison.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def retriever_figure() -> Path:
    rows = read_csv(REPORTS / "retriever_comparison.csv")
    labels = [r["retriever"].replace("rrf vector_weight=", "RRF w=") for r in rows]
    hit1 = [float(r["hit@1"]) for r in rows]
    mrr = [float(r["mrr"]) for r in rows]
    positions = range(len(rows))
    fig, axis = plt.subplots(figsize=(9, 3.8))
    axis.bar([p - 0.2 for p in positions], hit1, width=0.4, label="hit@1", color="#2f6f9f")
    axis.bar([p + 0.2 for p in positions], mrr, width=0.4, label="MRR", color="#8ab4d8")
    axis.set_xticks(list(positions))
    axis.set_xticklabels(labels, rotation=20, ha="right")
    axis.set_ylim(0.7, 1.0)
    axis.set_title("Retrieval quality by ranking strategy (54 questions)")
    axis.grid(axis="y", alpha=0.3)
    axis.legend()
    fig.tight_layout()
    out = FIGURES / "retriever_comparison.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> int:
    for path in (chunking_figure(), retriever_figure()):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
