from pathlib import Path

import pytest

from rag.index import Retriever, build_retriever, load_documents

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(scope="module")
def retriever() -> Retriever:
    return Retriever.from_documents(load_documents(DATA_DIR))


def test_top_result_matches_the_question_topic(retriever):
    cases = {
        "كام يوم إجازة سنوية؟": "الإجازة السنوية",
        "الضمان بتاع شاشة نيل فيو 27 كام شهر؟": "الشاشات والملحقات",
        "مدة الإشعار عند الاستقالة كام يوم؟": "الاستقالة وإنهاء الخدمة",
        "الاستضافة السحابية بكام في الشهر؟": "البرمجيات والخدمات",
    }
    for question, expected_heading in cases.items():
        top = retriever.search(question, k=1)[0]
        assert top.chunk.heading == expected_heading, question


def test_exact_product_code_is_found_by_bm25(retriever):
    hits = retriever.search_bm25("NR-AX6", k=3)
    assert hits
    assert "NR-AX6" in retriever.chunks[hits[0][0]].text


def test_search_returns_at_most_k_results(retriever):
    assert len(retriever.search("إجازة", k=2)) <= 2


def test_empty_query_returns_nothing(retriever):
    assert retriever.search("؟؟؟", k=3) == []


def test_index_survives_a_save_and_load_round_trip(retriever, tmp_path):
    path = retriever.save(tmp_path / "index.json")
    reloaded = Retriever.load(path)
    assert len(reloaded.chunks) == len(retriever.chunks)
    question = "كام يوم إجازة سنوية؟"
    assert reloaded.search(question, k=1)[0].chunk.id == retriever.search(question, k=1)[0].chunk.id


def test_cache_is_reused_and_invalidated_by_document_changes(tmp_path):
    cache_dir = tmp_path / "cache"
    first = build_retriever(DATA_DIR, cache_dir=cache_dir)
    assert len(list(cache_dir.glob("index-*.json"))) == 1
    second = build_retriever(DATA_DIR, cache_dir=cache_dir)
    assert [c.id for c in second.chunks] == [c.id for c in first.chunks]

    other_dir = tmp_path / "docs"
    other_dir.mkdir()
    (other_dir / "note.md").write_text("# ملاحظة\n\nمحتوى مختلف تمامًا.", encoding="utf-8")
    build_retriever(other_dir, cache_dir=cache_dir)
    assert len(list(cache_dir.glob("index-*.json"))) == 2


def test_retriever_requires_chunks():
    with pytest.raises(ValueError):
        Retriever([], embedder=None, vectors=[], tokens=[])
