"""Shared helpers for the comparison scripts: build an index, score a ranking.

``run_eval.py`` measures the shipped configuration. The comparison scripts swap
one part of it at a time (the chunker, the retriever) and need the same
scaffolding, so it lives here instead of being copied three times.
"""
from __future__ import annotations

from pathlib import Path

from eval.dataset import Question, section_counts
from eval.metrics import mean_reciprocal_rank, terms_present
from rag.chunking import Chunk, chunk_markdown, load_documents
from rag.embeddings import get_embedder
from rag.index import Retriever
from rag.normalize import tokenize
from rag.pipeline import RAGPipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def load_docs():
    return load_documents(DATA_DIR)


def naive_fixed_chunks(text: str, doc_id: str, doc_title: str, max_chars: int) -> list[Chunk]:
    """Baseline chunker: character windows, no sentence awareness.

    It keeps the section heading so the comparison isolates one variable - does
    cutting on sentences instead of characters help? - rather than comparing a
    chunker that has metadata against one that does not.
    """
    sections: list[tuple[str, list[str]]] = []
    heading = ""
    buffer: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("#"):
            if buffer:
                sections.append((heading, buffer))
                buffer = []
            hashes = len(line) - len(line.lstrip("#"))
            heading = line[hashes:].strip() if hashes > 1 else ""
            continue
        if line:
            buffer.append(line)
    if buffer:
        sections.append((heading, buffer))

    chunks: list[Chunk] = []
    for section_heading, lines in sections:
        body = " ".join(lines)
        step = max(1, int(max_chars * 0.9))
        for start in range(0, len(body), step):
            piece = body[start : start + max_chars].strip()
            if len(piece) < 40:
                continue
            chunks.append(
                Chunk(
                    id=f"{doc_id}-{len(chunks):03d}",
                    doc_id=doc_id,
                    doc_title=doc_title,
                    heading=section_heading,
                    index=len(chunks),
                    text=piece,
                )
            )
    return chunks


def build_chunks(docs, mode: str, max_chars: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc_id, title, text in docs:
        if mode == "sentences":
            chunks.extend(
                chunk_markdown(text, doc_id=doc_id, doc_title=title, max_chars=max_chars, overlap_sentences=overlap)
            )
        elif mode == "fixed":
            chunks.extend(naive_fixed_chunks(text, doc_id, title, max_chars))
        else:
            raise ValueError(f"unknown chunk mode {mode!r}")
    return chunks


def retriever_from_chunks(chunks: list[Chunk]) -> Retriever:
    embedder = get_embedder("tfidf")
    texts = [chunk.retrieval_text for chunk in chunks]
    embedder.fit(texts)
    vectors = [embedder.embed(text) for text in texts]
    tokens = [tokenize(text) for text in texts]
    return Retriever(chunks, embedder, vectors, tokens)


def ranking_metrics(retriever: Retriever, questions: list[Question], scorer, k: int = 4) -> dict:
    """hit@1, hit@3, MRR for an arbitrary ranking function.

    ``scorer(query, k)`` returns ``[(chunk, score), ...]`` - chunks, not
    indices, because ``Chunk.index`` counts inside its own document.
    """
    hit1 = hit3 = 0
    ranks: list[int | None] = []
    total = 0
    for item in questions:
        if not item.answerable:
            continue
        total += 1
        ordered = scorer(item.question, k)
        rank = None
        for position, (chunk, _score) in enumerate(ordered, start=1):
            if chunk.doc_id == item.expected_doc and chunk.heading == item.expected_heading:
                rank = position
                break
        ranks.append(rank)
        hit1 += rank == 1
        hit3 += rank is not None and rank <= 3
    return {
        "questions": total,
        "hit@1": round(hit1 / total, 3),
        "hit@3": round(hit3 / total, 3),
        "mrr": round(mean_reciprocal_rank(ranks), 3),
    }


def answer_metrics(retriever: Retriever, questions: list[Question], settings, k: int = 4) -> dict:
    """Share of answers with every gold fact, and with the right citation.

    Term coverage on its own rewards quoting a long passage, so it is always
    read next to citation accuracy: an answer that contains the number but cites
    the wrong section is not an answer.
    """
    pipeline = RAGPipeline(retriever, settings)
    answerable = [item for item in questions if item.answerable]
    correct = cited = 0
    for item in answerable:
        answer = pipeline.answer(item.question, top_k=k)
        correct += terms_present(answer.text, item.expected_terms)
        if answer.sources:
            top = answer.sources[0]
            cited += (top.doc_id, top.heading) == (item.expected_doc, item.expected_heading)
    return {
        "term_coverage": round(correct / len(answerable), 3),
        "citation_accuracy": round(cited / len(answerable), 3),
    }


def section_total(retriever: Retriever) -> dict:
    return section_counts(retriever.chunks)
