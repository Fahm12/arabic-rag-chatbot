from pathlib import Path

import pytest

from rag.config import Settings
from rag.embeddings import EmbedderError, get_embedder
from rag.llm import ExtractiveAnswerer, build_context
from rag.pipeline import RAGPipeline

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(scope="module")
def pipeline() -> RAGPipeline:
    settings = Settings.from_env(env={"LLM_PROVIDER": "extractive"}, data_dir=DATA_DIR)
    return RAGPipeline.from_settings(settings)


def test_answer_cites_its_sources(pipeline):
    answer = pipeline.answer("كام يوم إجازة مرضية بأجر كامل؟")
    assert answer.provider == "extractive"
    assert answer.sources
    assert [source.number for source in answer.sources] == list(range(1, len(answer.sources) + 1))
    assert "[1]" in answer.text
    assert "15" in answer.text


def test_answer_keeps_a_passage_together(pipeline):
    answer = pipeline.answer("الضمان بتاع شاشة نيل فيو 27 كام شهر؟")
    assert "36" in answer.text
    assert "NV-27Q" in answer.text


def test_unknown_question_is_labelled_instead_of_invented(pipeline):
    answer = pipeline.answer("إيه هو لون مبنى الشركة؟")
    assert "أقرب جزء موجود" in answer.text or "لم أجد" in answer.text


def test_empty_question_is_rejected(pipeline):
    answer = pipeline.answer("   ")
    assert "اكتب سؤالًا" in answer.text


def test_missing_openai_key_degrades_instead_of_crashing():
    settings = Settings.from_env(env={"LLM_PROVIDER": "openai", "OPENAI_API_KEY": ""}, data_dir=DATA_DIR)
    pipeline = RAGPipeline.from_settings(settings)
    assert pipeline.provider is None
    assert "not usable" in pipeline.degraded_note
    answer = pipeline.answer("كام يوم إجازة مرضية بأجر كامل؟")
    assert answer.provider == "extractive"
    assert "15" in answer.text


def test_context_is_numbered_and_budgeted(pipeline):
    hits = pipeline.retrieve("إجازة", top_k=4)
    context, citations = build_context(hits, max_chars=300)
    assert context.startswith("[1]")
    assert len(citations) == context.count("المستند:") or len(citations) == 1


def test_extractive_answerer_handles_no_hits():
    assert "لم أجد" in ExtractiveAnswerer().answer("سؤال", [])


def test_unknown_embedding_provider_is_rejected():
    with pytest.raises(EmbedderError):
        get_embedder("not-a-provider")


def test_unknown_llm_provider_is_rejected():
    with pytest.raises(ValueError):
        Settings.from_env(env={"LLM_PROVIDER": "gpt-9000"}, data_dir=DATA_DIR)
