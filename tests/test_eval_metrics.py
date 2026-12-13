"""Unit tests for the scoring functions behind the numbers in the README.

Each metric is checked on a hand-built example where the right answer is obvious,
so a silent change in the arithmetic shows up here before it reaches a report.
"""
from __future__ import annotations

from dataclasses import dataclass

import pytest

from eval.dataset import Question, label_errors
from eval.metrics import (
    claim_sentences,
    first_rank,
    is_abstention,
    mean_reciprocal_rank,
    numbers_in,
    percentile,
    precision_at_k,
    recall_at_k,
    sentence_support,
    terms_present,
    unsupported_numbers,
)


@dataclass
class FakeChunk:
    doc_id: str
    heading: str


@dataclass
class FakeHit:
    chunk: FakeChunk


def hit(doc_id: str, heading: str) -> FakeHit:
    return FakeHit(FakeChunk(doc_id, heading))


def test_terms_present_folds_arabic_spelling_variants():
    text = "الإجازة السنوية 21 يوم عمل"
    assert terms_present(text, ["21"])
    assert terms_present(text, ["الاجازه"])  # alef and ta marbuta folded
    assert not terms_present(text, ["26"])


def test_numbers_in_normalises_thousands_separators():
    assert numbers_in("الميزانية 15,000 جنيه") == {"15000"}
    assert numbers_in("لا يوجد رقم") == set()


def test_first_rank_finds_the_gold_section():
    hits = [hit("hr", "الإجازة المرضية"), hit("hr", "الإجازة السنوية")]
    assert first_rank(hits, "hr", "الإجازة السنوية") == 2
    assert first_rank(hits, "hr", "لا يوجد") is None


def test_recall_and_precision_use_the_section_as_relevance():
    hits = [hit("hr", "الإجازة السنوية"), hit("hr", "الإجازة المرضية")]
    assert recall_at_k(hits, "hr", "الإجازة السنوية", relevant_chunks=2, k=4) == 0.5
    assert precision_at_k(hits, "hr", "الإجازة السنوية", k=2) == 0.5
    assert recall_at_k(hits, "hr", "الإجازة السنوية", relevant_chunks=0, k=4) == 0.0


def test_mrr_averages_hits_and_misses():
    assert mean_reciprocal_rank([1, 2, None]) == pytest.approx((1 + 0.5 + 0) / 3)
    assert mean_reciprocal_rank([]) == 0.0


def test_abstention_is_read_from_the_answer_text_or_missing_sources():
    assert is_abstention("لم أجد إجابة في المستندات المتاحة.", [hit("a", "b")])
    assert is_abstention("حسب المستندات المتاحة: ...", [])
    assert not is_abstention("حسب المستندات المتاحة: 21 يوم", [hit("a", "b")])


def test_claim_sentences_drop_presentation_lines():
    answer = "حسب المستندات المتاحة:\n\n**الإجازة السنوية** [1]\n\n- الرصيد 21 يوم.\n\n_(إجابة مستخرجة)_"
    assert claim_sentences(answer) == ["الرصيد 21 يوم."]


def test_sentence_support_flags_a_drifting_sentence():
    context = ["رصيد الإجازة السنوية 21 يوم عمل لكل سنة خدمة كاملة."]
    grounded = "رصيد الإجازة السنوية 21 يوم عمل."
    drifting = "الشركة تقدم تأمينًا على السيارات لكل الموظفين."
    ratio, unsupported = sentence_support(grounded, context)
    assert ratio == 1.0 and unsupported == []
    ratio, unsupported = sentence_support(drifting, context)
    assert ratio == 0.0 and unsupported == [drifting]


def test_unsupported_numbers_ignores_the_citation_marker():
    context = ["سقف الإقامة 2500 جنيه لليلة."]
    answer = "**المصروفات والسفر** [1]\n\n- سقف الإقامة 2500 جنيه لليلة."
    assert unsupported_numbers(answer, context) == []
    assert unsupported_numbers(answer + "\n- وسقف الإقامة 4000 جنيه.", context) == ["4000"]


def test_percentile_is_nearest_rank():
    assert percentile([1, 2, 3, 4], 0.5) == 3
    assert percentile([], 0.95) == 0.0


def test_label_errors_catch_a_gold_section_that_does_not_exist():
    chunks = [FakeChunk("hr", "الإجازة السنوية")]
    good = [
        Question(
            id="q1",
            question="؟",
            category="hr",
            expected_doc="hr",
            expected_heading="الإجازة السنوية",
            expected_terms=("21",),
        )
    ]
    bad = [
        Question(
            id="q2",
            question="؟",
            category="hr",
            expected_doc="hr",
            expected_heading="لا يوجد",
            expected_terms=("1",),
        )
    ]
    assert label_errors(good, chunks) == []
    assert "q2" in label_errors(bad, chunks)[0]
