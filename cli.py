"""Ask the Arabic RAG bot from a terminal.

    python cli.py "كام يوم إجازة سنوية؟"
    python cli.py --k 5 --show-context "الضمان بتاع الشاشة كام شهر؟"
    python cli.py            # interactive mode
"""
from __future__ import annotations

import argparse
import sys

from rag.config import Settings, load_env_file
from rag.pipeline import RAGPipeline


def print_answer(pipeline: RAGPipeline, question: str, top_k: int, show_context: bool) -> None:
    answer = pipeline.answer(question, top_k=top_k)
    print()
    print(answer.text)
    if answer.sources:
        print()
        print("المصادر / sources:")
        for source in answer.sources:
            print(f"  [{source.number}] {source.label}  (score={source.score})")
            print(f"      {source.snippet}")
    print()
    print(f"[provider={answer.provider}  degraded={answer.degraded}  {answer.latency_ms} ms]")
    if answer.note:
        print(f"[note] {answer.note}")
    if show_context:
        print()
        print("--- retrieved context ---")
        for hit in pipeline.retrieve(question, top_k=top_k):
            print(f"[{hit.chunk.id}] vector={hit.vector_score:.3f} bm25={hit.bm25_score:.2f} {hit.citation}")
            print(hit.chunk.text)
            print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Arabic RAG chatbot - command line demo")
    parser.add_argument("question", nargs="*", help="the question, in Arabic; omit for interactive mode")
    parser.add_argument("--k", type=int, default=None, help="number of chunks to retrieve")
    parser.add_argument("--data-dir", default=None, help="folder with the .md documents")
    parser.add_argument("--show-context", action="store_true", help="print the retrieved chunks")
    args = parser.parse_args(argv)

    load_env_file()
    settings = Settings.from_env(data_dir=args.data_dir)
    pipeline = RAGPipeline.from_settings(settings)
    top_k = args.k or settings.top_k

    print(f"provider={settings.llm_provider}  embeddings={settings.embedding_provider}  "
          f"chunks={len(pipeline.retriever.chunks)}  top_k={top_k}")
    if pipeline.degraded_note:
        print(f"[note] {pipeline.degraded_note}")

    question = " ".join(args.question).strip()
    if question:
        print_answer(pipeline, question, top_k, args.show_context)
        return 0

    print("اكتب سؤالك (Ctrl+D أو كلمة exit للخروج)")
    while True:
        try:
            line = input("\n> ").strip()
        except EOFError:
            print()
            return 0
        if not line or line.lower() in {"exit", "quit", "خروج"}:
            return 0
        print_answer(pipeline, line, top_k, args.show_context)


if __name__ == "__main__":
    sys.exit(main())
