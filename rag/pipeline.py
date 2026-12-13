"""End-to-end RAG pipeline: documents -> chunks -> index -> retrieve -> answer."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import Settings
from .index import SearchHit, build_retriever
from .llm import (
    SYSTEM_PROMPT,
    ExtractiveAnswerer,
    LLMError,
    build_context,
    build_provider,
    build_user_message,
)


ABSTAIN_TEXT = (
    "لم أجد إجابة موثوقة في المستندات المتاحة. "
    "جرّب صياغة السؤال بكلمات أخرى أو أضف المستند المناسب."
)


@dataclass
class Source:
    """A citation shown under an answer."""

    number: int
    doc_id: str
    doc_title: str
    heading: str
    score: float
    snippet: str

    @property
    def label(self) -> str:
        title = self.doc_title or self.doc_id
        return f"{title} › {self.heading}" if self.heading else title


@dataclass
class Answer:
    question: str
    text: str
    sources: list[Source] = field(default_factory=list)
    provider: str = "extractive"
    degraded: bool = False
    note: str = ""
    latency_ms: int = 0

    def citations(self) -> str:
        if not self.sources:
            return ""
        return "\n".join(f"[{s.number}] {s.label}" for s in self.sources)


def _snippet(text: str, limit: int = 220) -> str:
    clean = " ".join(text.split())
    return clean if len(clean) <= limit else clean[: limit - 1].rstrip() + "…"


class RAGPipeline:
    """Small facade the UI, CLI and tests all use."""

    def __init__(self, retriever, settings: Settings, provider=None) -> None:
        self.retriever = retriever
        self.settings = settings
        self.provider = provider if provider is not None else build_provider(settings)
        self.extractive = ExtractiveAnswerer()
        self.degraded_note = ""
        if self.provider is None and settings.llm_provider != "extractive":
            self.degraded_note = (
                f"LLM_PROVIDER={settings.llm_provider} is configured but not usable "
                "(missing key or provider unreachable); answering in extractive mode."
            )

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "RAGPipeline":
        settings = settings or Settings.from_env()
        retriever = build_retriever(
            settings.data_dir,
            cache_dir=settings.index_cache_dir,
            embedding_provider=settings.embedding_provider,
            embedding_model=settings.embedding_model,
            max_chars=settings.chunk_max_chars,
            overlap_sentences=settings.chunk_overlap_sentences,
        )
        return cls(retriever, settings)

    @classmethod
    def from_data_dir(cls, data_dir: str | Path, **overrides) -> "RAGPipeline":
        settings = Settings.from_env(data_dir=data_dir)
        if overrides:
            settings = Settings(**{**settings.__dict__, **overrides})
        return cls.from_settings(settings)

    # -- work ---------------------------------------------------------------
    def retrieve(self, question: str, top_k: int | None = None) -> list[SearchHit]:
        k = top_k or self.settings.top_k
        return self.retriever.search(question, k=k)

    def answer(self, question: str, top_k: int | None = None) -> Answer:
        question = (question or "").strip()
        if not question:
            return Answer(question="", text="اكتب سؤالًا أولًا.", provider=self._provider_name())
        started = time.perf_counter()
        hits = self.retrieve(question, top_k=top_k)
        sources = [
            Source(
                number=number,
                doc_id=hit.chunk.doc_id,
                doc_title=hit.chunk.doc_title,
                heading=hit.chunk.heading,
                score=round(hit.score, 4),
                snippet=_snippet(hit.chunk.text),
            )
            for number, hit in enumerate(hits, start=1)
        ]

        if not hits:
            return Answer(
                question=question,
                text="لم أجد أي جزء من المستندات له علاقة بالسؤال. جرّب كلمات مختلفة أو أضف المستند المناسب.",
                sources=[],
                provider=self._provider_name(),
                latency_ms=int((time.perf_counter() - started) * 1000),
            )

        if self._should_abstain(question, hits):
            return Answer(
                question=question,
                text=ABSTAIN_TEXT,
                sources=sources,
                provider=self._provider_name(),
                note="abstained: the best passage covered too little of the question",
                latency_ms=int((time.perf_counter() - started) * 1000),
            )

        text, degraded, note = self._generate(question, hits)
        return Answer(
            question=question,
            text=text,
            sources=sources,
            provider="extractive" if degraded else self._provider_name(),
            degraded=degraded,
            note=note,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

    # -- internals ----------------------------------------------------------
    def _should_abstain(self, question: str, hits: list[SearchHit]) -> bool:
        """Refuse to answer when the best passage is a weak match.

        Two signals can trigger a refusal: how much of the question's
        vocabulary the passage covers, and the lexical BM25 score. Either one
        set below its threshold refuses. Both thresholds default to 0, which
        disables the gate, because ``eval/abstention_curve.py`` shows that every
        threshold that catches an unanswerable question also refuses real ones
        on this corpus.
        """
        top = hits[0]
        coverage = self.extractive._coverage(question, top)
        weak_coverage = self.settings.abstain_coverage > 0 and coverage < self.settings.abstain_coverage
        weak_score = self.settings.abstain_bm25 > 0 and top.bm25_score < self.settings.abstain_bm25
        return weak_coverage or weak_score

    def _provider_name(self) -> str:
        return getattr(self.provider, "name", "extractive") if self.provider else "extractive"

    def _generate(self, question: str, hits: list[SearchHit]) -> tuple[str, bool, str]:
        if self.provider is None:
            return self.extractive.answer(question, hits), False, self.degraded_note
        context, _ = build_context(hits, max_chars=self.settings.max_context_chars)
        try:
            text = self.provider.complete(SYSTEM_PROMPT, build_user_message(question, context))
            return text, False, ""
        except LLMError as exc:
            fallback = self.extractive.answer(question, hits)
            return fallback, True, f"{self._provider_name()} failed: {exc}"
