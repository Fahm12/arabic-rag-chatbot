"""The labelled question set: loading it and checking it against the corpus."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

QUESTIONS_PATH = Path(__file__).with_name("questions.jsonl")


@dataclass(frozen=True)
class Question:
    """One labelled question.

    ``expected_heading`` is the section that must answer it, and
    ``expected_terms`` are the facts the answer has to contain (a number, a
    product code, a rule). Unanswerable questions carry neither: the only
    correct behaviour there is to decline.
    """

    id: str
    question: str
    category: str
    answerable: bool = True
    expected_doc: str = ""
    expected_heading: str = ""
    expected_terms: tuple[str, ...] = ()


def load_questions(path: str | Path = QUESTIONS_PATH) -> list[Question]:
    path = Path(path)
    items: list[Question] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{number}: invalid JSON ({exc})") from exc
        items.append(
            Question(
                id=raw["id"],
                question=raw["question"],
                category=raw.get("category", "general"),
                answerable=raw.get("answerable", True),
                expected_doc=raw.get("expected_doc", ""),
                expected_heading=raw.get("expected_heading", ""),
                expected_terms=tuple(raw.get("expected_terms", ())),
            )
        )
    ids = [item.id for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate question ids")
    return items


def section_counts(chunks) -> dict[tuple[str, str], int]:
    """How many chunks each ``(doc_id, heading)`` section produced."""
    counts: dict[tuple[str, str], int] = {}
    for chunk in chunks:
        key = (chunk.doc_id, chunk.heading)
        counts[key] = counts.get(key, 0) + 1
    return counts


def label_errors(questions: list[Question], chunks) -> list[str]:
    """Gold sections that do not exist in the corpus.

    A label that points at a section the chunker never produced would quietly
    score as a retrieval miss, so the runner refuses to report numbers until
    the labels and the corpus agree.
    """
    counts = section_counts(chunks)
    errors: list[str] = []
    for item in questions:
        if not item.answerable:
            continue
        key = (item.expected_doc, item.expected_heading)
        if key not in counts:
            errors.append(f"{item.id}: no section {key[0]} › {key[1]!r}")
        if not item.expected_terms:
            errors.append(f"{item.id}: answerable question has no expected_terms")
    return errors
