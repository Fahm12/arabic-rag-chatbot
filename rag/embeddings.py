"""Pluggable text embedders.

Default is a small TF-IDF model written here (word unigrams + bigrams + per-word
character trigrams). Character n-grams matter for Arabic: the language is
morphologically rich, so "الإجازات" / "إجازة" / "بإجازة" share roots and stems
that a plain word index would treat as three unrelated terms.

The optional ``sentence-transformers`` path swaps in a multilingual dense model
with the same interface; nothing else in the pipeline changes.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

from .normalize import tokenize

Vector = dict[int, float]


class EmbedderError(RuntimeError):
    """Raised when an embedder cannot be built (missing package, bad model)."""


@dataclass
class TfidfEmbedder:
    """Sparse TF-IDF over word unigrams, word bigrams and char trigrams."""

    max_features: int = 60000
    vocab: dict[str, int] = field(default_factory=dict)
    idf: list[float] = field(default_factory=list)
    name: str = "tfidf"

    # -- feature extraction -------------------------------------------------
    # Feature family weights: a whole word is a strong signal, a word bigram is
    # a stronger one (it captures "الإجازة السنوية" as a unit), and character
    # trigrams are deliberately down-weighted - they add recall for Arabic
    # morphology but they also match almost anything.
    WORD_WEIGHT = 1.0
    BIGRAM_WEIGHT = 1.6
    CHAR_WEIGHT = 0.5

    @classmethod
    def _features(cls, text: str) -> Counter:
        tokens = tokenize(text)
        feats: Counter = Counter()
        for token in tokens:
            feats[f"w:{token}"] += cls.WORD_WEIGHT
            if len(token) >= 3:
                for i in range(len(token) - 2):
                    feats[f"c:{token[i:i + 3]}"] += cls.CHAR_WEIGHT
        for left, right in zip(tokens, tokens[1:]):
            feats[f"b:{left} {right}"] += cls.BIGRAM_WEIGHT
        return feats

    # -- training -----------------------------------------------------------
    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        if not texts:
            raise EmbedderError("cannot fit an embedder on an empty corpus")
        df: Counter = Counter()
        for text in texts:
            df.update(self._features(text).keys())
        ranked = sorted(df.items(), key=lambda kv: (-kv[1], kv[0]))[: self.max_features]
        self.vocab = {feat: i for i, (feat, _) in enumerate(ranked)}
        n_docs = len(texts)
        self.idf = [math.log((1 + n_docs) / (1 + count)) + 1.0 for _, count in ranked]
        return self

    # -- encoding -----------------------------------------------------------
    def embed(self, text: str) -> Vector:
        if not self.vocab:
            raise EmbedderError("embedder is not fitted; call fit() first")
        counts = Counter()
        for feat, count in self._features(text).items():
            idx = self.vocab.get(feat)
            if idx is not None:
                counts[idx] += count
        vector: Vector = {}
        for idx, count in counts.items():
            vector[idx] = (1.0 + math.log(count)) * self.idf[idx]
        return _l2_normalize(vector)

    # -- persistence --------------------------------------------------------
    def state(self) -> dict:
        return {"name": self.name, "vocab": self.vocab, "idf": self.idf}

    @classmethod
    def from_state(cls, state: dict) -> "TfidfEmbedder":
        return cls(vocab=dict(state["vocab"]), idf=list(state["idf"]))


@dataclass
class SentenceTransformerEmbedder:
    """Optional dense embedder backed by sentence-transformers."""

    model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    name: str = "sentence-transformers"
    _model: object | None = field(default=None, repr=False)

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise EmbedderError(
                    "sentence-transformers is not installed. Run "
                    "`pip install sentence-transformers`, or set "
                    "EMBEDDING_PROVIDER=tfidf to use the built-in model."
                ) from exc
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def fit(self, texts: list[str]) -> "SentenceTransformerEmbedder":  # noqa: ARG002
        self._load()
        return self

    def embed(self, text: str) -> Vector:
        model = self._load()
        vector = model.encode([text], normalize_embeddings=True)[0]
        return {i: float(value) for i, value in enumerate(vector) if abs(float(value)) > 1e-8}

    def state(self) -> dict:
        return {"name": self.name, "model_name": self.model_name}

    @classmethod
    def from_state(cls, state: dict) -> "SentenceTransformerEmbedder":
        return cls(model_name=state.get("model_name", cls.model_name))


def _l2_normalize(vector: Vector) -> Vector:
    norm = math.sqrt(sum(value * value for value in vector.values()))
    if norm == 0:
        return {}
    return {idx: value / norm for idx, value in vector.items()}


def dot(left: Vector, right: Vector) -> float:
    """Cosine similarity for two L2-normalized sparse vectors."""
    if len(left) > len(right):
        left, right = right, left
    return sum(value * right.get(idx, 0.0) for idx, value in left.items())


def get_embedder(provider: str, model_name: str = "") -> TfidfEmbedder | SentenceTransformerEmbedder:
    if provider == "tfidf":
        return TfidfEmbedder()
    if provider == "sentence-transformers":
        return SentenceTransformerEmbedder(model_name=model_name or SentenceTransformerEmbedder.model_name)
    raise EmbedderError(f"unknown embedding provider {provider!r}")


def embedder_from_state(state: dict):
    if state.get("name") == "sentence-transformers":
        return SentenceTransformerEmbedder.from_state(state)
    return TfidfEmbedder.from_state(state)
