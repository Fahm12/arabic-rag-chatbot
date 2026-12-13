"""Runtime configuration, read from environment variables (and a local .env)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"


def load_env_file(path: str | Path = PROJECT_ROOT / ".env") -> None:
    """Minimal .env loader: KEY=VALUE lines, ``#`` comments, no interpolation.

    Keeping this in-house means the project has no dependency just to read a
    config file, so ``python cli.py`` runs on a bare Python install.
    """
    env_path = Path(path)
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        os.environ.setdefault(key, value)


def _int(env: dict, name: str, default: int) -> int:
    raw = env.get(name, "")
    try:
        return int(raw) if str(raw).strip() else default
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _float(env: dict, name: str, default: float) -> float:
    raw = env.get(name, "")
    try:
        return float(raw) if str(raw).strip() else default
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    """Everything the pipeline needs to run, resolved once at startup."""

    data_dir: Path = DEFAULT_DATA_DIR
    llm_provider: str = "extractive"  # extractive | openai | ollama
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"
    embedding_provider: str = "tfidf"  # tfidf | sentence-transformers
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    top_k: int = 4
    chunk_max_chars: int = 600
    chunk_overlap_sentences: int = 1
    max_context_chars: int = 4000
    # Abstention gate. Off by default: on this corpus no lexical threshold
    # separates "close but absent" questions from real ones, and the sweep in
    # eval/abstention_curve.py shows the cost of turning it on.
    abstain_coverage: float = 0.0
    abstain_bm25: float = 0.0
    temperature: float = 0.1
    index_cache_dir: Path = PROJECT_ROOT / ".index"

    @classmethod
    def from_env(cls, env: dict | None = None, data_dir: str | Path | None = None) -> "Settings":
        env = dict(os.environ if env is None else env)
        provider = (env.get("LLM_PROVIDER") or "extractive").strip().lower()
        embedder = (env.get("EMBEDDING_PROVIDER") or "tfidf").strip().lower()
        if provider not in {"extractive", "openai", "ollama"}:
            raise ValueError(
                f"unknown LLM_PROVIDER {provider!r}; use extractive, openai or ollama"
            )
        if embedder not in {"tfidf", "sentence-transformers"}:
            raise ValueError(
                f"unknown EMBEDDING_PROVIDER {embedder!r}; use tfidf or sentence-transformers"
            )
        return cls(
            data_dir=Path(data_dir) if data_dir else Path(env.get("DATA_DIR") or DEFAULT_DATA_DIR),
            llm_provider=provider,
            openai_api_key=(env.get("OPENAI_API_KEY") or "").strip(),
            openai_model=(env.get("OPENAI_MODEL") or "gpt-4o-mini").strip(),
            ollama_base_url=(env.get("OLLAMA_BASE_URL") or "http://localhost:11434").rstrip("/"),
            ollama_model=(env.get("OLLAMA_MODEL") or "qwen2.5:7b").strip(),
            embedding_provider=embedder,
            embedding_model=(
                env.get("EMBEDDING_MODEL")
                or "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
            ).strip(),
            top_k=_int(env, "TOP_K", 4),
            chunk_max_chars=_int(env, "CHUNK_MAX_CHARS", 600),
            chunk_overlap_sentences=_int(env, "CHUNK_OVERLAP_SENTENCES", 1),
            max_context_chars=_int(env, "MAX_CONTEXT_CHARS", 4000),
            abstain_coverage=_float(env, "ABSTAIN_COVERAGE", 0.0),
            abstain_bm25=_float(env, "ABSTAIN_BM25", 0.0),
            temperature=_float(env, "LLM_TEMPERATURE", 0.1),
            index_cache_dir=Path(env.get("INDEX_CACHE_DIR") or PROJECT_ROOT / ".index"),
        )

    @property
    def llm_ready(self) -> bool:
        """True when a real LLM can be called with the current settings."""
        if self.llm_provider == "openai":
            return bool(self.openai_api_key)
        return self.llm_provider == "ollama"
