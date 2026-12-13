"""Answer generators: a hosted LLM, a local LLM, or a no-model extractive mode.

Every provider implements the same tiny contract, so the pipeline does not care
which one is active. If the configured provider fails (no key, network error,
Ollama not running) the pipeline degrades to the extractive answerer instead of
returning an error page - the demo always answers something grounded.
"""
from __future__ import annotations

import json
import math
import re
import urllib.error
import urllib.request
from dataclasses import dataclass

from .index import SearchHit
from .normalize import tokenize

SYSTEM_PROMPT = """أنت مساعد داخلي يجيب بالعربية الفصحى المبسطة اعتمادًا على مستندات الشركة المرفقة فقط.

القواعد:
1. استخدم المعلومات الموجودة في «المستندات» فقط. لا تعتمد على معرفة خارجية.
2. بعد كل معلومة اكتب رقم المصدر بين قوسين مربعين، مثل [1] أو [2].
3. لو الإجابة غير موجودة في المستندات، اكتب بالحرف: «المعلومة غير موجودة في المستندات المتاحة» واقترح سؤالًا أوضح.
4. كن مختصرًا: من جملتين إلى خمس جمل، بدون مقدمات ولا حشو.
5. لو المستندات فيها أرقام أو تواريخ أو مبالغ، اذكرها كما هي بدون تقريب."""

_BULLET_BREAK = re.compile(r"\s+-\s+")

_NOT_FOUND = "لم أجد إجابة في المستندات المتاحة. جرّب صياغة السؤال بكلمات أخرى أو أضف المستند المناسب."


class LLMError(RuntimeError):
    """Provider call failed; the pipeline falls back to extractive answers."""


@dataclass
class LLMResult:
    text: str
    provider: str
    degraded: bool = False
    error: str = ""


def build_context(hits: list[SearchHit], max_chars: int = 4000) -> tuple[str, list[str]]:
    """Number the retrieved chunks for citation, respecting a context budget."""
    blocks: list[str] = []
    citations: list[str] = []
    used = 0
    for number, hit in enumerate(hits, start=1):
        label = hit.citation
        block = (
            f"[{number}] المستند: {hit.chunk.doc_title or hit.chunk.doc_id}\n"
            f"القسم: {hit.chunk.heading or 'عام'}\n"
            f"النص: {hit.chunk.text}"
        )
        if used + len(block) > max_chars and blocks:
            break
        blocks.append(block)
        citations.append(label)
        used += len(block)
    return "\n\n".join(blocks), citations


def build_user_message(question: str, context: str) -> str:
    return f"المستندات:\n\n{context}\n\n---\n\nالسؤال: {question}"


class ExtractiveAnswerer:
    """No-model mode: answer with the most relevant passage, quoted verbatim.

    This is the honest fallback. It never invents text, it keeps the citation,
    and it keeps a passage's sentences together so a product name stays next to
    its price. When the best passage is a weak match it says so instead of
    dressing up an unrelated paragraph as an answer.
    """

    name = "extractive"
    MAX_CHARS = 520
    MAX_SENTENCES = 6
    # A passage counts as a real match when most content words of the question
    # appear in it, or when the lexical score is strong. Below that we still
    # show the closest passage, but labelled as such.
    CONFIDENT_COVERAGE = 0.5
    CONFIDENT_BM25 = 3.0

    def answer(self, question: str, hits: list[SearchHit]) -> str:
        if not hits:
            return _NOT_FOUND
        top = hits[0]
        sentences = self._select_sentences(question, hits)
        if not sentences:
            return _NOT_FOUND

        confident = self._coverage(question, top) >= self.CONFIDENT_COVERAGE or top.bm25_score >= self.CONFIDENT_BM25
        lines: list[str] = []
        if confident:
            lines.append("حسب المستندات المتاحة:")
        else:
            lines.append("لم أجد في المستندات جزءًا يجيب على السؤال مباشرة. أقرب جزء موجود:")
        lines.append("")
        if top.chunk.heading:
            lines.append(f"**{top.chunk.heading}** [1]")
            lines.append("")

        used = 0
        for sentence in sentences:
            if used + len(sentence) > self.MAX_CHARS and used:
                break
            # Chunking packs sentences with spaces, so bullets lose their line
            # breaks. Put them back for display; the text itself is unchanged.
            lines.append("- " + _BULLET_BREAK.sub(chr(10) + "- ", sentence))
            used += len(sentence)
        lines.append("")
        lines.append("_(إجابة مستخرجة من النصوص مباشرة، بدون نموذج لغوي)_")
        return "\n".join(lines)

    def _select_sentences(self, question: str, hits: list[SearchHit]) -> list[str]:
        """Pick the passages that answer the question, from the whole top section.

        Quoting only the first chunk loses a fact whenever a long section is
        split in two: the question lands on chunk 1 and the number it asks for
        lives in chunk 2. So every chunk of the winning section is a candidate,
        passages are scored by how much of the question they cover, and the best
        few are kept in their original reading order. The citation stays correct
        because every candidate comes from that one section.

        The unit is a whole line, not a sentence: in the product catalog each
        bullet carries the product and its price, and cutting between them
        produces answers like "السعر 2,300 جنيه" with no product attached.
        """
        top = hits[0]
        section = (top.chunk.doc_id, top.chunk.heading)
        candidates = [hit for hit in hits if (hit.chunk.doc_id, hit.chunk.heading) == section] or [top]

        query_terms = set(tokenize(question))
        scored: list[tuple[float, int, int, str]] = []
        seen: set[str] = set()
        for hit in candidates:
            for position, sentence in enumerate(self._passages(hit.chunk.text)):
                key = sentence.strip()
                if key in seen:
                    continue
                seen.add(key)
                terms = set(tokenize(sentence))
                score = len(query_terms & terms) / len(query_terms) if query_terms else 0.0
                scored.append((score, hit.chunk.index, position, sentence))

        scored.sort(key=lambda item: (-item[0], item[1], item[2]))
        chosen: list[tuple[int, int, str]] = []
        used = 0
        for _score, chunk_index, position, sentence in scored:
            if len(chosen) >= self.MAX_SENTENCES:
                break
            if used + len(sentence) > self.MAX_CHARS and chosen:
                continue
            chosen.append((chunk_index, position, sentence))
            used += len(sentence)
        chosen.sort(key=lambda item: (item[0], item[1]))
        return [sentence for _chunk, _position, sentence in chosen]

    @staticmethod
    def _coverage(question: str, hit: SearchHit) -> float:
        """Share of the question's content words that appear in the passage."""
        query_terms = set(tokenize(question))
        if not query_terms:
            return 0.0
        passage_terms = set(tokenize(hit.chunk.retrieval_text))
        return len(query_terms & passage_terms) / len(query_terms)

    @staticmethod
    def _passages(text: str) -> list[str]:
        """Bullets and lines as whole units; a very long line falls back to sentences."""
        passages: list[str] = []
        for line in text.splitlines():
            line = re.sub(r"^\s*[-*•]\s*", "", line).strip()
            if not line:
                continue
            if len(line) > 900:
                passages.extend(ExtractiveAnswerer._sentences(line))
            else:
                passages.append(line)
        return passages

    @staticmethod
    def _sentences(text: str) -> list[str]:
        cleaned = []
        for sentence in re.split(r"(?<=[.!?؟۔…])\s+|\n+", text):
            sentence = re.sub(r"^\s*[-*•]\s*", "", sentence).strip()
            if sentence:
                cleaned.append(sentence)
        return cleaned


class OpenAIProvider:
    """Chat Completions over plain HTTPS (no SDK, so no extra dependency)."""

    name = "openai"

    def __init__(self, api_key: str, model: str = "gpt-4o-mini", temperature: float = 0.1, timeout: int = 45):
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.timeout = timeout

    def complete(self, system: str, user: str) -> str:
        if not self.api_key:
            raise LLMError("OPENAI_API_KEY is empty")
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        request = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            raise LLMError(f"OpenAI HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise LLMError(f"OpenAI request failed: {exc}") from exc
        try:
            return data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, AttributeError) as exc:
            raise LLMError("OpenAI returned an unexpected payload") from exc


class OllamaProvider:
    """Local LLM through Ollama's HTTP API: free, offline, no API key."""

    name = "ollama"

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "qwen2.5:7b",
                 temperature: float = 0.1, timeout: int = 120):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.timeout = timeout

    def complete(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": self.temperature},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise LLMError(
                f"could not reach Ollama at {self.base_url} (is `ollama serve` running?): {exc}"
            ) from exc
        except json.JSONDecodeError as exc:
            raise LLMError("Ollama returned a non-JSON response") from exc
        text = (data.get("message") or {}).get("content", "").strip()
        if not text:
            raise LLMError("Ollama returned an empty answer")
        return text


def build_provider(settings) -> object | None:
    """Return the configured provider, or None to use extractive mode."""
    if settings.llm_provider == "openai":
        if not settings.openai_api_key:
            return None
        return OpenAIProvider(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            temperature=settings.temperature,
        )
    if settings.llm_provider == "ollama":
        return OllamaProvider(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            temperature=settings.temperature,
        )
    return None
