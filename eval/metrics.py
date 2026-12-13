"""Scoring functions for the RAG evaluation suite.

Every function here is pure: it takes plain data (retrieved hits, answer text,
gold labels) and returns a number or a small report. Keeping the arithmetic out
of the runner means each metric can be unit-tested on a hand-built example
(``tests/test_eval_metrics.py``), which is the only way to trust a number that
ends up in a README.
"""
from __future__ import annotations

import re
from statistics import mean

from rag.normalize import fold_for_match, split_sentences, tokenize

# Numbers keep their separators here; ``numbers_in`` normalises them.
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")

# Lines the answerer adds for presentation, not as claims about the documents.
_SCAFFOLD_PREFIXES = ("حسب المستندات", "لم أجد", "_(إجابة", "**", "_(")


def fold(text: str) -> str:
    """Normalised text used for substring checks (alef/ya/ta-marbuta folded)."""
    return fold_for_match(text or "")


def terms_present(text: str, terms) -> bool:
    """True when every gold term appears in ``text`` after normalisation."""
    folded = fold(text)
    return all(fold(term) in folded for term in terms)


def numbers_in(text: str) -> set[str]:
    """Numbers in the text, separators removed, so ``15,000`` equals ``15000``."""
    found: set[str] = set()
    for raw in _NUMBER_RE.findall(text or ""):
        cleaned = raw.replace(",", "").rstrip(".")
        if cleaned:
            found.add(cleaned)
    return found


def first_rank(hits, gold_doc: str, gold_heading: str) -> int | None:
    """1-based rank of the first hit from the gold section, or None."""
    for position, hit in enumerate(hits, start=1):
        if hit.chunk.doc_id == gold_doc and hit.chunk.heading == gold_heading:
            return position
    return None


def recall_at_k(hits, gold_doc: str, gold_heading: str, relevant_chunks: int, k: int) -> float:
    """Share of the gold section's chunks that made it into the top ``k``."""
    if relevant_chunks <= 0:
        return 0.0
    found = sum(
        1
        for hit in hits[:k]
        if hit.chunk.doc_id == gold_doc and hit.chunk.heading == gold_heading
    )
    return min(found, relevant_chunks) / relevant_chunks


def precision_at_k(hits, gold_doc: str, gold_heading: str, k: int) -> float:
    """Share of the top ``k`` hits that come from the gold section."""
    top = hits[:k]
    if not top:
        return 0.0
    relevant = sum(
        1
        for hit in top
        if hit.chunk.doc_id == gold_doc and hit.chunk.heading == gold_heading
    )
    return relevant / len(top)


def mean_reciprocal_rank(ranks) -> float:
    """Mean of 1/rank over all questions; a miss scores 0."""
    ranks = list(ranks)
    if not ranks:
        return 0.0
    return mean([1.0 / rank if rank else 0.0 for rank in ranks])


def is_abstention(answer_text: str, sources) -> bool:
    """True when the pipeline declined to answer instead of guessing."""
    if not sources:
        return True
    folded = fold(answer_text)
    return "لم اجد" in folded


def claim_sentences(answer_text: str) -> list[str]:
    """Sentences that assert something, with the answerer's presentation removed."""
    sentences: list[str] = []
    for line in (answer_text or "").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(_SCAFFOLD_PREFIXES):
            continue
        stripped = re.sub(r"^[-*•]\s*", "", stripped)
        for sentence in split_sentences(stripped):
            if tokenize(sentence):
                sentences.append(sentence)
    return sentences


def sentence_support(
    answer_text: str,
    context_texts: list[str],
    min_overlap: float = 0.6,
) -> tuple[float, list[str]]:
    """Share of answer sentences whose content words are mostly in the context.

    This is a cheap, model-free faithfulness check: it cannot prove an answer is
    correct, but it does catch an answer that drifts away from the passages it
    cites. Returns ``(supported_ratio, unsupported_sentences)``.
    """
    context_tokens: set[str] = set()
    for text in context_texts:
        context_tokens.update(tokenize(text))
    supported = 0
    unsupported: list[str] = []
    for sentence in claim_sentences(answer_text):
        tokens = set(tokenize(sentence))
        if not tokens:
            continue
        overlap = len(tokens & context_tokens) / len(tokens)
        if overlap >= min_overlap:
            supported += 1
        else:
            unsupported.append(sentence)
    total = supported + len(unsupported)
    return (supported / total if total else 1.0), unsupported


def unsupported_numbers(answer_text: str, context_texts: list[str]) -> list[str]:
    """Numbers the answer asserts that appear in none of the cited passages.

    Only the answer's claim sentences count: the citation marker ``[1]`` and the
    answerer's own footer are presentation, not claims, and would otherwise show
    up as invented numbers.
    """
    allowed: set[str] = set()
    for text in context_texts:
        allowed |= numbers_in(text)
    claimed = "\n".join(claim_sentences(answer_text))
    return sorted(numbers_in(claimed) - allowed)


def percentile(values, fraction: float) -> float:
    """Nearest-rank percentile, good enough for a latency table."""
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = max(0, min(len(ordered) - 1, round(fraction * (len(ordered) - 1))))
    return ordered[index]
