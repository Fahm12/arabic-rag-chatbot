from pathlib import Path

import pytest

from rag.chunking import Chunk, chunk_markdown, load_documents
from rag.normalize import split_sentences

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

SAMPLE = """# سياسة تجريبية

## الإجازة السنوية

- رصيد الإجازة 21 يومًا. تُقدم قبل 10 أيام. تُرحّل 5 أيام فقط للسنة التالية.

## الإجازة المرضية

- يحق للموظف 15 يومًا بأجر كامل. يجب إرسال تقرير طبي خلال 48 ساعة.
"""


def test_chunks_never_exceed_the_budget():
    chunks = chunk_markdown(SAMPLE * 4, doc_id="doc", doc_title="سياسة", max_chars=120)
    assert chunks
    assert all(len(chunk.text) <= 120 for chunk in chunks)


def test_overlap_never_pushes_a_chunk_over_the_budget():
    text = "## قسم\n\n" + " ".join(["كلمة طويلة هنا."] * 20)
    for budget in (80, 100, 140):
        chunks = chunk_markdown(text, doc_id="doc", max_chars=budget, overlap_sentences=2)
        assert all(len(chunk.text) <= budget for chunk in chunks), budget


def test_every_chunk_carries_its_section_heading():
    chunks = chunk_markdown(SAMPLE, doc_id="doc", max_chars=200)
    headings = {chunk.heading for chunk in chunks}
    assert "الإجازة السنوية" in headings
    assert "الإجازة المرضية" in headings


def test_heading_is_weighted_in_retrieval_text():
    chunk = Chunk(id="d-000", doc_id="d", doc_title="t", heading="الإجازة السنوية", index=0, text="نص")
    assert chunk.retrieval_text.count("الإجازة السنوية") == 2
    assert chunk.retrieval_text.endswith("نص")


def test_chunks_keep_whole_sentences():
    chunks = chunk_markdown(SAMPLE, doc_id="doc", max_chars=90)
    for chunk in chunks:
        last = split_sentences(chunk.text)[-1]
        assert last in chunk.text


def test_consecutive_chunks_overlap_by_a_sentence():
    text = "## قسم\n\n- جملة أولى هنا وزيادة. جملة ثانية هنا وزيادة. جملة ثالثة هنا وزيادة. جملة رابعة هنا وزيادة."
    chunks = chunk_markdown(text, doc_id="doc", max_chars=80, overlap_sentences=1)
    assert len(chunks) >= 2
    first_tail = split_sentences(chunks[0].text)[-1]
    assert first_tail in chunks[1].text


def test_long_single_sentence_is_split_on_word_boundary():
    sentence = " ".join(["كلمة"] * 40) + "."
    chunks = chunk_markdown(f"## قسم\n\n{sentence}", doc_id="doc", max_chars=80)
    assert all(len(chunk.text) <= 80 for chunk in chunks)
    assert all("كلم" in chunk.text for chunk in chunks)


def test_max_chars_must_be_reasonable():
    with pytest.raises(ValueError):
        chunk_markdown(SAMPLE, doc_id="doc", max_chars=20)


def test_demo_documents_load_with_titles():
    docs = load_documents(DATA_DIR)
    ids = [doc_id for doc_id, _, _ in docs]
    assert "hr_policy_ar" in ids
    assert "products_catalog_ar" in ids
    assert all(title for _, title, _ in docs)


def test_missing_data_dir_raises():
    with pytest.raises(FileNotFoundError):
        load_documents(DATA_DIR / "does-not-exist")
