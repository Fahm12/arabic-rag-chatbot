"""Arabic RAG chatbot: a small, dependency-free retrieval-augmented QA core."""

from .config import Settings
from .pipeline import Answer, RAGPipeline, Source

__all__ = ["Settings", "RAGPipeline", "Answer", "Source"]
__version__ = "0.1.0"
