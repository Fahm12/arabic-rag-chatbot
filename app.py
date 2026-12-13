"""Streamlit interface for the Arabic RAG chatbot.

    streamlit run app.py

Runs with zero configuration: TF-IDF retrieval plus the extractive answerer.
Set LLM_PROVIDER=openai (+ OPENAI_API_KEY) or LLM_PROVIDER=ollama to get
composed answers from a language model instead.
"""
from __future__ import annotations

import streamlit as st

from rag.config import Settings, load_env_file
from rag.pipeline import RAGPipeline

load_env_file()

# (short button label, full question) - short labels so the buttons do not clip
SUGGESTIONS = [
    ("الإجازة السنوية", "كام يوم إجازة سنوية؟"),
    ("العمل عن بُعد", "هل ينفع أشتغل من البيت؟ وكم يوم في الشهر؟"),
    ("سعر لابتوب", "سعر نيل بوك برو 14 كام؟"),
    ("ضمان الشاشة", "الضمان بتاع شاشة نيل فيو 27 كام شهر؟"),
    ("إرجاع البرامج", "هل البرامج والاشتراكات قابلة للإرجاع؟"),
    ("التأمين الصحي", "مين مغطى في التأمين الصحي والحد السنوي كام؟"),
]

RTL_CSS = """
<style>
[data-testid="stChatMessageContent"], [data-testid="stExpander"] { direction: rtl; text-align: right; }
[data-testid="stChatMessageContent"] p, [data-testid="stChatMessageContent"] li { text-align: right; }
[data-testid="stChatMessageContent"] pre, [data-testid="stChatMessageContent"] code { direction: ltr; text-align: left; }
.block-container { padding-top: 2rem; }
</style>
"""


@st.cache_resource(show_spinner="جاري بناء الفهرس...")
def get_pipeline(data_dir: str, embedding_provider: str, llm_provider: str,
                 chunk_max_chars: int, cache_key: str) -> RAGPipeline:
    settings = Settings.from_env()
    settings = Settings(**{**settings.__dict__,
                           "data_dir": settings.data_dir,
                           "embedding_provider": embedding_provider,
                           "llm_provider": llm_provider,
                           "chunk_max_chars": chunk_max_chars})
    return RAGPipeline.from_settings(settings)


def main() -> None:
    st.set_page_config(page_title="مساعد المستندات العربية", page_icon="📚", layout="wide")
    st.markdown(RTL_CSS, unsafe_allow_html=True)

    base = Settings.from_env()
    pipeline = get_pipeline(str(base.data_dir), base.embedding_provider, base.llm_provider,
                            base.chunk_max_chars, cache_key=f"{base.embedding_provider}-{base.chunk_max_chars}")

    with st.sidebar:
        st.subheader("إعدادات")
        top_k = st.slider("عدد المقاطع المسترجَعة", 1, 8, base.top_k)
        provider_label = {
            "extractive": "استخراجي (بدون نموذج لغوي)",
            "openai": f"OpenAI · {base.openai_model}",
            "ollama": f"Ollama · {base.ollama_model}",
        }.get(base.llm_provider, base.llm_provider)
        st.caption(f"مزوّد الإجابة: {provider_label}")
        st.caption(f"طريقة التمثيل: {base.embedding_provider}")
        st.caption(f"عدد المقاطع في الفهرس: {len(pipeline.retriever.chunks)}")
        st.divider()
        st.caption("المستندات المحمّلة:")
        for doc_id, title in sorted({(c.doc_id, c.doc_title) for c in pipeline.retriever.chunks}):
            st.caption(f"• {title or doc_id}")
        st.divider()
        st.caption("المشروع مفتوح المصدر: استرجاع هجين (TF-IDF + BM25) وتقطيع عربي يراعي الجمل.")

    st.title("مساعد المستندات العربية")
    st.caption("اسأل بالعربي عن سياسات الشركة أو كتالوج المنتجات. الإجابة مبنية على المستندات فقط، وكل إجابة معاها مصادرها.")
    st.caption("المستندات تجريبية لشركة وهمية (شركة النيل للتقنية) عشان أي حد يقدر يجرب المشروع من غير بيانات حقيقية.")

    if pipeline.degraded_note:
        st.warning(pipeline.degraded_note)

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if not st.session_state.messages:
        st.write("أسئلة للتجربة:")
        for row_start in range(0, len(SUGGESTIONS), 3):
            columns = st.columns(3)
            for column, (label, question_text) in zip(columns, SUGGESTIONS[row_start:row_start + 3]):
                if column.button(label, use_container_width=True):
                    st.session_state.pending = question_text
                    st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            for source in message.get("sources", []):
                st.caption(f"[{source['number']}] {source['label']}")

    question = st.chat_input("اكتب سؤالك...")
    if "pending" in st.session_state:
        question = st.session_state.pop("pending")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    answer = pipeline.answer(question, top_k=top_k)
    with st.chat_message("assistant"):
        st.markdown(answer.text)
        if answer.sources:
            with st.expander("المصادر والمقاطع المسترجَعة"):
                for source in answer.sources:
                    st.markdown(f"**[{source.number}]** {source.label}  \n`score {source.score}`")
                    st.caption(source.snippet)
        st.caption(f"provider: {answer.provider} · {answer.latency_ms} ms")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer.text,
            "sources": [
                {"number": s.number, "label": s.label, "score": s.score, "snippet": s.snippet}
                for s in answer.sources
            ],
        }
    )


main()
