"""In-memory retrieval index: vector search + BM25, fused with RRF.

Why hybrid? Dense/TF-IDF vectors are good at paraphrase ("كام يوم إجازة؟" vs
"الإجازة السنوية 21 يومًا"), BM25 is good at exact rare terms (a product SKU, a
policy code). Reciprocal Rank Fusion combines the two rankings without needing
to calibrate their scores, which is what makes it safe to swap embedders.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .chunking import Chunk, chunk_markdown, load_documents
from .embeddings import EmbedderError, Vector, dot, embedder_from_state, get_embedder
from .normalize import tokenize

RRF_K = 60
# Weight of the vector ranking when fusing. 1.0 (equal weight) let the TF-IDF
# branch drag the top answer down on this corpus; eval/compare_retrievers.py
# measures 1.0 vs 0.5 vs 0.25 and the README records the numbers.
VECTOR_WEIGHT = 0.5
BM25_K1 = 1.5
BM25_B = 0.75


@dataclass
class SearchHit:
    """One retrieved chunk with the scores that produced it."""

    chunk: Chunk
    score: float
    vector_score: float
    bm25_score: float

    @property
    def citation(self) -> str:
        label = self.chunk.doc_title or self.chunk.doc_id
        if self.chunk.heading:
            return f"{label} › {self.chunk.heading}"
        return label


class Retriever:
    """Holds chunks, their vectors and BM25 statistics."""

    def __init__(
        self,
        chunks: list[Chunk],
        embedder,
        vectors: list[Vector],
        tokens: list[list[str]],
    ) -> None:
        if not chunks:
            raise ValueError("cannot build a retriever with no chunks")
        if len(chunks) != len(vectors) != len(tokens):
            raise ValueError("chunks, vectors and tokens must be the same length")
        self.chunks = chunks
        self.embedder = embedder
        self.vectors = vectors
        self.tokens = tokens
        self.doc_freq = Counter()
        for chunk_tokens in tokens:
            self.doc_freq.update(set(chunk_tokens))
        self.avg_len = sum(len(t) for t in tokens) / len(tokens) or 1.0
        self._n = len(tokens)

    # -- construction -------------------------------------------------------
    @classmethod
    def from_documents(
        cls,
        docs: list[tuple[str, str, str]],
        embedding_provider: str = "tfidf",
        embedding_model: str = "",
        max_chars: int = 600,
        overlap_sentences: int = 1,
    ) -> "Retriever":
        chunks: list[Chunk] = []
        for doc_id, title, text in docs:
            chunks.extend(
                chunk_markdown(
                    text,
                    doc_id=doc_id,
                    doc_title=title,
                    max_chars=max_chars,
                    overlap_sentences=overlap_sentences,
                )
            )
        if not chunks:
            raise ValueError("documents produced no chunks; check the data directory")
        embedder = get_embedder(embedding_provider, embedding_model)
        texts = [chunk.retrieval_text for chunk in chunks]
        embedder.fit(texts)
        vectors = [embedder.embed(text) for text in texts]
        tokens = [tokenize(text) for text in texts]
        return cls(chunks, embedder, vectors, tokens)

    @classmethod
    def from_data_dir(cls, data_dir: str | Path, **kwargs) -> "Retriever":
        return cls.from_documents(load_documents(data_dir), **kwargs)

    # -- search -------------------------------------------------------------
    def search_vector(self, query: str, k: int = 4) -> list[tuple[int, float]]:
        query_vector = self.embedder.embed(query)
        scored = [(i, dot(query_vector, vector)) for i, vector in enumerate(self.vectors)]
        scored = [pair for pair in scored if pair[1] > 0]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:k]

    def search_bm25(self, query: str, k: int = 4) -> list[tuple[int, float]]:
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        scores = []
        for i, chunk_tokens in enumerate(self.tokens):
            counts = Counter(chunk_tokens)
            length = len(chunk_tokens) or 1
            score = 0.0
            for token in query_tokens:
                tf = counts.get(token, 0)
                if not tf:
                    continue
                df = self.doc_freq.get(token, 0)
                idf = math.log(1 + (self._n - df + 0.5) / (df + 0.5))
                denom = tf + BM25_K1 * (1 - BM25_B + BM25_B * length / self.avg_len)
                score += idf * (tf * (BM25_K1 + 1)) / denom
            if score > 0:
                scores.append((i, score))
        scores.sort(key=lambda pair: (-pair[1], pair[0]))
        return scores[:k]

    def search(self, query: str, k: int = 4, candidates: int = 12) -> list[SearchHit]:
        """Hybrid search: fuse vector and BM25 rankings with RRF."""
        vector_hits = self.search_vector(query, k=candidates)
        bm25_hits = self.search_bm25(query, k=candidates)
        if not vector_hits and not bm25_hits:
            return []

        vector_scores = dict(vector_hits)
        bm25_scores = dict(bm25_hits)
        fused: dict[int, float] = {}
        for rank, (idx, _) in enumerate(vector_hits, start=1):
            fused[idx] = fused.get(idx, 0.0) + VECTOR_WEIGHT / (RRF_K + rank)
        for rank, (idx, _) in enumerate(bm25_hits, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + rank)

        ordered = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [
            SearchHit(
                chunk=self.chunks[idx],
                score=score,
                vector_score=vector_scores.get(idx, 0.0),
                bm25_score=bm25_scores.get(idx, 0.0),
            )
            for idx, score in ordered
        ]

    # -- persistence --------------------------------------------------------
    def to_state(self) -> dict:
        return {
            "version": 1,
            "chunks": [
                {
                    "id": c.id,
                    "doc_id": c.doc_id,
                    "doc_title": c.doc_title,
                    "heading": c.heading,
                    "index": c.index,
                    "text": c.text,
                }
                for c in self.chunks
            ],
            "vectors": [{str(i): v for i, v in vec.items()} for vec in self.vectors],
            "tokens": self.tokens,
            "embedder": self.embedder.state(),
        }

    @classmethod
    def from_state(cls, state: dict) -> "Retriever":
        chunks = [Chunk(**chunk) for chunk in state["chunks"]]
        vectors = [{int(i): v for i, v in vec.items()} for vec in state["vectors"]]
        embedder = embedder_from_state(state["embedder"])
        return cls(chunks, embedder, vectors, state["tokens"])

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_state(), ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Retriever":
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_state(state)


def documents_fingerprint(docs: list[tuple[str, str, str]], settings_key: str = "") -> str:
    """Content hash used to decide whether a cached index is still valid."""
    digest = hashlib.sha256()
    for doc_id, title, text in docs:
        digest.update(doc_id.encode("utf-8"))
        digest.update(title.encode("utf-8"))
        digest.update(text.encode("utf-8"))
    digest.update(settings_key.encode("utf-8"))
    return digest.hexdigest()[:16]


def build_retriever(
    data_dir: str | Path,
    cache_dir: str | Path | None = None,
    embedding_provider: str = "tfidf",
    embedding_model: str = "",
    max_chars: int = 600,
    overlap_sentences: int = 1,
) -> Retriever:
    """Build a retriever, reusing a cached index when the documents are unchanged."""
    docs = load_documents(data_dir)
    settings_key = f"{embedding_provider}|{embedding_model}|{max_chars}|{overlap_sentences}"
    fingerprint = documents_fingerprint(docs, settings_key)
    cache_path = Path(cache_dir) / f"index-{fingerprint}.json" if cache_dir else None
    if cache_path and cache_path.exists():
        try:
            return Retriever.load(cache_path)
        except (json.JSONDecodeError, KeyError, EmbedderError):
            cache_path.unlink(missing_ok=True)
    retriever = Retriever.from_documents(
        docs,
        embedding_provider=embedding_provider,
        embedding_model=embedding_model,
        max_chars=max_chars,
        overlap_sentences=overlap_sentences,
    )
    if cache_path:
        retriever.save(cache_path)
    return retriever
