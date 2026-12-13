"""Sentence-aware chunking for Arabic markdown documents.

Splitting Arabic text on character counts alone cuts sentences in half, which
destroys meaning and retrieval quality. This chunker works on sentences, packs
them up to a character budget, and carries a small sentence overlap so a fact
that straddles a boundary is still retrievable from one chunk.

Markdown headings are tracked and attached to every chunk, so a chunk about
"الإجازة المرضية" still knows it belongs to "سياسة الموارد البشرية".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .normalize import split_sentences

DEFAULT_MAX_CHARS = 600
DEFAULT_OVERLAP_SENTENCES = 1
# Section headings are short, human-written topic labels ("الإجازة السنوية"),
# so they are the strongest topic signal a chunk has. They are counted twice in
# the text we index; it measurably helps separate look-alike sections such as
# "الإجازة السنوية" and "الإجازة المرضية".
HEADING_WEIGHT = 2


@dataclass
class Chunk:
    """One retrievable unit of text."""

    id: str
    doc_id: str
    doc_title: str
    heading: str
    index: int
    text: str
    metadata: dict = field(default_factory=dict)

    @property
    def retrieval_text(self) -> str:
        """Text indexed for this chunk: weighted heading first, then the body."""
        if not self.heading:
            return self.text
        return "\n".join([self.heading] * HEADING_WEIGHT + [self.text])


def _split_long_sentence(sentence: str, max_chars: int) -> list[str]:
    """Last resort: cut an over-long sentence on word boundaries."""
    words = sentence.split()
    out, cur, size = [], [], 0
    for word in words:
        if cur and size + len(word) + 1 > max_chars:
            out.append(" ".join(cur))
            cur, size = [], 0
        cur.append(word)
        size += len(word) + 1
    if cur:
        out.append(" ".join(cur))
    return out or [sentence]


def _pack(
    sentences: list[str],
    max_chars: int,
    overlap_sentences: int,
) -> list[str]:
    """Pack sentences into strings no longer than ``max_chars``."""
    pieces: list[str] = []
    for sentence in sentences:
        if len(sentence) > max_chars:
            pieces.extend(_split_long_sentence(sentence, max_chars))
        else:
            pieces.append(sentence)

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for piece in pieces:
        if current and current_len + len(piece) + 1 > max_chars:
            chunks.append(" ".join(current))
            kept = current[-overlap_sentences:] if overlap_sentences else []
            # Drop overlap sentences that would not leave room for this piece,
            # otherwise the overlap itself can push a chunk past the budget.
            while kept and sum(len(s) + 1 for s in kept) + len(piece) + 1 > max_chars:
                kept.pop(0)
            current = kept
            current_len = sum(len(s) + 1 for s in current)
        current.append(piece)
        current_len += len(piece) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_markdown(
    text: str,
    doc_id: str,
    doc_title: str = "",
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_sentences: int = DEFAULT_OVERLAP_SENTENCES,
) -> list[Chunk]:
    """Chunk one markdown document into :class:`Chunk` objects."""
    if max_chars < 80:
        raise ValueError("max_chars must be at least 80 characters")

    sections: list[tuple[str, list[str]]] = []
    heading = ""
    buffer: list[str] = []
    title = doc_title
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("#"):
            hashes = len(line) - len(line.lstrip("#"))
            name = line[hashes:].strip()
            if buffer:
                sections.append((heading, buffer))
                buffer = []
            if hashes == 1 and not title:
                title = name
            heading = name if hashes > 1 else ""
            continue
        if line:
            buffer.append(line)
    if buffer:
        sections.append((heading, buffer))

    chunks: list[Chunk] = []
    for section_heading, lines in sections:
        body = "\n".join(lines)
        sentences = split_sentences(body)
        for piece in _pack(sentences, max_chars, overlap_sentences):
            chunk = Chunk(
                id=f"{doc_id}-{len(chunks):03d}",
                doc_id=doc_id,
                doc_title=title,
                heading=section_heading,
                index=len(chunks),
                text=piece,
            )
            chunks.append(chunk)
    return chunks


def load_documents(data_dir: str | Path) -> list[tuple[str, str, str]]:
    """Load ``*.md`` / ``*.txt`` documents as ``(doc_id, title, text)``."""
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"data directory not found: {data_path}")
    docs: list[tuple[str, str, str]] = []
    for path in sorted(data_path.iterdir()):
        if path.suffix.lower() not in {".md", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8")
        title = ""
        for line in text.splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
                break
        docs.append((path.stem, title or path.stem, text))
    if not docs:
        raise ValueError(f"no .md or .txt documents found in {data_path}")
    return docs
