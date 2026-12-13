# Arabic RAG Chatbot

A retrieval-augmented question answering app for **Arabic company documents**. You ask a question in Arabic, it finds the right passage in the documents and answers from that passage only, with a citation to the section it came from.

Built as a small, readable reference implementation: about 1,400 lines of Python including tests, no framework, and a retrieval core that runs on the standard library alone.

**العربية:** شرح المشروع بالعربي في نهاية هذا الملف ([اضغط هنا](#بالعربي)).

## Contents

- [What it does](#what-it-does)
- [Why Arabic needs its own pipeline](#why-arabic-needs-its-own-pipeline)
- [How it works](#how-it-works)
- [Quickstart](#quickstart)
- [Configuration](#configuration)
- [Example questions and answers](#example-questions-and-answers)
- [Results](#results)
- [Design decisions and trade-offs](#design-decisions-and-trade-offs)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Project structure](#project-structure)
- [Tests](#tests)
- [بالعربي](#بالعربي)

## What it does

- Loads Arabic `.md` / `.txt` documents from `data/`.
- Splits them with a **sentence-aware chunker** that respects Arabic sentence boundaries and keeps the markdown section heading attached to every chunk.
- Indexes chunks twice: **TF-IDF vectors** (word unigrams, word bigrams, character trigrams) and **BM25** statistics.
- Retrieves with **hybrid search**: both rankings are fused with Reciprocal Rank Fusion, so an exact product code and a paraphrased question both work.
- Answers with a **pluggable provider**: OpenAI, a local Ollama model, or a built-in extractive mode that needs no model and no API key.
- Ships a **Streamlit UI**, a **CLI**, a **test suite** and an **evaluation harness** with a 16-question golden set.

The demo corpus is two fictional documents in `data/`: an HR policy and a product catalog for a made-up company, so anyone can clone the repo and run it end to end.

## Why Arabic needs its own pipeline

Most RAG tutorials assume English. Dropping Arabic into them fails in ways that are easy to miss:

| Problem | Example | What this project does |
| --- | --- | --- |
| Same word, different spelling | `إجازة` / `اجازة` / `الإجازة` | Folds alef variants, ya/alef maqsura, ta marbuta, removes harakat and tatweel (`rag/normalize.py`) |
| Rich inflection | `الإجازة` / `إجازات` / `بإجازة` are one concept | Light stemmer (prefix + suffix stripping, never below 3 letters) plus character trigrams |
| Arabic punctuation sits inside the Arabic Unicode block | `؟` stays glued to the word with `\w` | Explicit punctuation removal before tokenizing |
| Sentence boundaries are not just `.` | `؟` `۔` `…` and line breaks in bullet lists | Terminator-aware sentence splitting |
| Character-count chunking cuts sentences in half | `...يجب إرسال تقرير طبي` + `خلال 48 ساعة...` in two chunks | Sentence packing with a character budget and a one-sentence overlap (`rag/chunking.py`) |
| Arabic-Indic digits | `٢١ يومًا` vs `21` | Digit folding at normalization time |

## How it works

```
documents (data/*.md)
      │  load_documents()                      rag/chunking.py
      ▼
sentence-aware chunker  ──►  chunks + section headings
      │
      ├──────────────►  TF-IDF vectors         rag/embeddings.py
      └──────────────►  BM25 statistics        rag/index.py
                              │
question ────────────────────►│
                              ▼
              hybrid retrieval, RRF fusion     rag/index.py
                              │  top-k chunks
                              ▼
        numbered context + Arabic system prompt rag/llm.py
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
     OpenAI              Ollama (local)      extractive fallback
        └─────────────────────┼─────────────────────┘
                              ▼
                 answer + citations            rag/pipeline.py
                              │
                 ┌────────────┴────────────┐
                 ▼                         ▼
          Streamlit UI                 CLI demo
            app.py                      cli.py
```

**1. Normalize and tokenize.** Arabic variants are folded, punctuation and harakat removed, digits normalized, then a light stemmer strips one prefix and one suffix. The same function runs on documents and on the question, which is what makes `الاجازات` and `إجازة` meet.

**2. Chunk by sentence.** Each markdown section becomes one or more chunks of at most `CHUNK_MAX_CHARS` characters. A sentence is never cut in half unless it alone is longer than the budget, in which case it is split on word boundaries. One sentence of overlap keeps facts that straddle a boundary retrievable.

**3. Weight the heading.** Section headings are the strongest topic signal a chunk has, so they are counted twice in the indexed text. This is what separates look-alike sections such as `الإجازة السنوية` and `الإجازة المرضية`.

**4. Index twice.** TF-IDF catches paraphrase through character trigrams and word bigrams. BM25 catches exact rare terms such as `NR-AX6` or `150,000`.

**5. Fuse and answer.** Both rankings are merged with Reciprocal Rank Fusion, so the two score scales never need calibrating. The top-k chunks go into a numbered context, and the answer provider is told to cite `[1]`, `[2]` and to say `المعلومة غير موجودة في المستندات المتاحة` when the documents do not cover the question.

## Quickstart

```bash
git clone https://github.com/Fahm12/arabic-rag-chatbot.git
cd arabic-rag-chatbot

python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py                                   # web UI on http://localhost:8501
```

Command line, no UI needed:

```bash
python cli.py "كام يوم إجازة سنوية؟"
python cli.py --k 5 --show-context "الضمان بتاع شاشة نيل فيو 27 كام شهر؟"
python cli.py                                          # interactive loop
```

The retrieval core has no third-party dependency, so this also works with nothing installed but Python 3.10+:

```bash
python cli.py "سعر نيل بوك برو 14 كام؟"
```

Add a language model for composed answers instead of quoted passages:

```bash
cp .env.example .env
# OpenAI (paid key)
echo "LLM_PROVIDER=openai" >> .env && echo "OPENAI_API_KEY=sk-..." >> .env
# or local and free
echo "LLM_PROVIDER=ollama" >> .env   # needs: ollama pull qwen2.5:7b && ollama serve
```

If the provider is configured but unusable (empty key, Ollama not running), the app does not crash: it falls back to extractive mode and shows a warning explaining why.

## Configuration

Every setting is an environment variable, read from the process or from a local `.env` file.

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_PROVIDER` | `extractive` | `extractive`, `openai` or `ollama` |
| `OPENAI_API_KEY` | empty | Required for `LLM_PROVIDER=openai` |
| `OPENAI_MODEL` | `gpt-4o-mini` | Any chat-completions model |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `OLLAMA_MODEL` | `qwen2.5:7b` | Any model you have pulled |
| `LLM_TEMPERATURE` | `0.1` | Sampling temperature |
| `EMBEDDING_PROVIDER` | `tfidf` | `tfidf` (built in) or `sentence-transformers` |
| `EMBEDDING_MODEL` | `paraphrase-multilingual-MiniLM-L12-v2` | Used when the dense embedder is on |
| `TOP_K` | `4` | Chunks retrieved per question |
| `CHUNK_MAX_CHARS` | `600` | Character budget per chunk |
| `CHUNK_OVERLAP_SENTENCES` | `1` | Sentences repeated between chunks |
| `MAX_CONTEXT_CHARS` | `4000` | Context budget sent to the model |
| `DATA_DIR` | `data` | Folder with the documents |
| `INDEX_CACHE_DIR` | `.index` | Where the index cache lives (safe to delete) |

The index is cached and keyed by a hash of the document contents plus the retrieval settings, so editing a document rebuilds it and reusing it costs nothing.

## Example questions and answers

Real output from `python cli.py`, with `LLM_PROVIDER=extractive` (no API key):

**س: كام يوم إجازة سنوية؟**

```
حسب المستندات المتاحة:

**الإجازة السنوية** [1]

- رصيد الإجازة السنوية 21 يوم عمل لكل سنة خدمة كاملة.
- يزيد الرصيد إلى 26 يوم عمل بعد إتمام 5 سنوات خدمة متصلة.
- طلب الإجازة يُقدم قبل 10 أيام عمل على الأقل حتى تتم الموافقة والترتيب مع الفريق.
- يُسمح بترحيل 5 أيام فقط للسنة التالية، وما زاد يُصرف بدلًا نقديًا في نهاية السنة.

_(إجابة مستخرجة من النصوص مباشرة، بدون نموذج لغوي)_
```

**س: سعر نيل بوك برو 14 كام؟**

```
حسب المستندات المتاحة:

**أجهزة اللابتوب** [1]

- نيل بوك برو 14، الكود NB-PRO-14: معالج Core i7، ذاكرة 16 جيجابايت، تخزين SSD بسعة 512 جيجابايت، شاشة 14 بوصة.
- السعر 32,500 جنيه، والضمان 24 شهرًا.
...
```

**س: عندكم شحن مجاني؟** (the documents do not say)

```
لم أجد في المستندات جزءًا يجيب على السؤال مباشرة. أقرب جزء موجود:

**الشاشات والملحقات** [1]
...
```

Extractive mode quotes the best passage instead of inventing an answer, and labels a weak match as a weak match. With `LLM_PROVIDER=openai` or `ollama` the same retrieved passages go to a model with this system prompt (`rag/llm.py`):

```
أنت مساعد داخلي يجيب بالعربية الفصحى المبسطة اعتمادًا على مستندات الشركة المرفقة فقط.

القواعد:
1. استخدم المعلومات الموجودة في «المستندات» فقط. لا تعتمد على معرفة خارجية.
2. بعد كل معلومة اكتب رقم المصدر بين قوسين مربعين، مثل [1] أو [2].
3. لو الإجابة غير موجودة في المستندات، اكتب بالحرف: «المعلومة غير موجودة في المستندات المتاحة»...
```

## Results

`python eval/run_eval.py` runs 16 questions against the two demo documents. Each question names the document and section that should answer it, and the numbers come from the retrieval layer only, so a change in chunking or scoring shows up immediately.

```
chunks=17  questions=16

id   rank  terms  question
q01  1     ok     كام يوم إجازة سنوية؟
q04  2     ok     لو مرضت، كام يوم بأجر كامل وإيه المطلوب مني؟
q10  1     ok     سعر نيل بوك برو 14 كام؟
q11  1     ok     الضمان بتاع شاشة نيل فيو 27 كام شهر؟
...

hit@1          94%
hit@3          100%
MRR            0.969
term coverage  100%
```

`hit@1` is 15 of 16. The miss is `q04` (sick leave): the annual-leave section ranks first because the question shares `إجازة`, `يوم` and `بأجر` with it, while the sick-leave answer sits at rank 2 and is always inside the top-3 the app actually sends to the model. That is the honest state of a lexical retriever, and it is why the app retrieves 4 chunks, not 1.

## Design decisions and trade-offs

- **TF-IDF by default instead of a dense model.** A dense model gives better paraphrase matching, but it needs `torch`, a model download, and a GPU or patience. The built-in TF-IDF keeps the demo runnable with zero dependencies and makes retrieval behavior explainable in a code review. The embedder interface is one class, so `EMBEDDING_PROVIDER=sentence-transformers` swaps it in.
- **Hybrid retrieval instead of one scorer.** Vector search handles wording changes, BM25 handles exact codes and amounts. RRF means the two do not need score calibration, which also makes swapping embedders safe.
- **Sentence-aware chunking instead of fixed windows.** Fixed windows cut Arabic sentences and separate a fact from its subject. Packing whole sentences costs a slightly uneven chunk size and buys readable, citable passages.
- **Extractive fallback instead of a hard failure.** A demo that crashes without an API key is a demo nobody runs. The fallback quotes the best passage, keeps the citation, and says plainly that no model was involved.
- **Context budget.** `MAX_CONTEXT_CHARS` trims the retrieved chunks before the prompt is built, so a long document cannot silently blow up the token bill.

## Limitations

- Retrieval is lexical by default: a question that shares no vocabulary with the documents (`الشغل من البيت` vs `العمل عن بُعد`) can miss unless the dense embedder is enabled.
- Only `.md` and `.txt` are loaded. No PDF, DOCX or scanned-image OCR yet, and Arabic PDFs usually need OCR.
- The chunker assumes markdown headings for section structure. Plain text still works but loses the heading signal.
- Extractive mode quotes a passage, it does not compose an answer, and it can quote a whole section when the question is narrow.
- Single-user demo: no auth, no per-document permissions, in-memory index, no streaming.
- The evaluation set is 16 hand-written questions on a small synthetic corpus. It measures retrieval, not answer faithfulness.

## Roadmap

- PDF and DOCX loaders, plus Arabic OCR for scans.
- Default to a multilingual dense embedder with a small cross-encoder reranker on top of the fused candidates.
- Answer faithfulness checks: verify every cited sentence exists in the cited chunk.
- Streaming responses and a FastAPI service next to the Streamlit app.
- Per-document access control for real company use.

## Deploy on Hugging Face Spaces (free)

The app is Space-ready: Streamlit SDK, `app.py` at the root, `requirements.txt` present.

1. Create a free account on [huggingface.co](https://huggingface.co) and a new Space with **SDK: Streamlit**.
2. Upload `app.py`, `requirements.txt`, the `rag/` and `data/` folders.
3. Add a `README.md` in the Space with this front matter:

```yaml
---
title: Arabic RAG Chatbot
emoji: 📚
colorFrom: green
colorTo: blue
sdk: streamlit
sdk_version: 1.32.0
app_file: app.py
pinned: false
---
```

4. Optional: add `OPENAI_API_KEY` as a Space secret and set `LLM_PROVIDER=openai` to switch from extractive answers to a model. Without a secret the Space still works in extractive mode.

## Project structure

```
arabic-rag-chatbot/
├── app.py                     Streamlit UI
├── cli.py                     terminal demo (single question or interactive)
├── conftest.py                puts the project on sys.path for pytest
├── rag/
│   ├── config.py              env + .env settings, no python-dotenv needed
│   ├── normalize.py           Arabic normalization, light stemmer, sentence split
│   ├── chunking.py            sentence-aware markdown chunker
│   ├── embeddings.py          TF-IDF embedder + optional sentence-transformers
│   ├── index.py               vector search, BM25, RRF fusion, index cache
│   ├── llm.py                 OpenAI, Ollama, extractive answerers
│   └── pipeline.py            retrieval -> context -> answer facade
├── data/
│   ├── hr_policy_ar.md        fictional HR policy (demo corpus)
│   └── products_catalog_ar.md fictional product catalog (demo corpus)
├── eval/
│   ├── questions.jsonl        16 golden questions with expected section
│   └── run_eval.py            hit@1, hit@3, MRR, term coverage
└── tests/                     37 tests: normalization, chunking, retrieval, pipeline
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

37 tests cover the parts that break silently: Arabic normalization and stemming, sentence splitting (including decimal numbers and bullet lines), chunk budgets and overlap, heading attachment, index save/load and cache invalidation, retrieval accuracy on the demo corpus, citation numbering, the no-key fallback path, and unknown-provider errors.

## License

MIT, see [LICENSE](LICENSE).

---

## بالعربي

**مساعد مستندات عربي مبني على تقنية RAG (استرجاع ثم إجابة).** بتسأل بالعربي عن سياسات الشركة أو كتالوج المنتجات، والمساعد يجيب من المستندات بس، وبيقولك القسم اللي الإجابة جاية منه.

### المشكلة

معظم شروحات RAG مكتوبة للإنجليزي، ولما تحط نص عربي فيها تلاقي مشاكل مش واضحة:

- نفس الكلمة تتكتب بأشكال مختلفة: `إجازة` و`اجازة` و`الإجازة`، فالبحث يعتبرها كلمات مختلفة.
- العربية فيها تصريف كتير: `إجازة` و`إجازات` و`بإجازة` كلها نفس المعنى.
- علامة الاستفهام العربية `؟` بتلزق في آخر الكلمة لو استخدمت `\w` عادي.
- التقطيع بعدد الحروف بيقطع الجملة العربية نصين، فتضيع المعلومة.
- الأرقام العربية `٢١` غير `21`.

### إزاي بيحلها

1. **تطبيع عربي** (`rag/normalize.py`): توحيد الألف والياء والتاء المربوطة، شيل التشكيل والتطويل، تحويل الأرقام العربية، وشيل علامات الترقيم العربية. وأخيرًا مُجذّر خفيف بيشيل أداة التعريف واللواحق الشائعة.
2. **تقطيع يحترم الجمل** (`rag/chunking.py`): بيجمع جمل كاملة لحد حد أقصى للحروف، مع جملة تداخل بين كل مقطعين، وبيحتفظ بعنوان القسم مع كل مقطع.
3. **فهرسة مرتين**: TF-IDF (كلمات + ثنائيات + مقاطع حروف) وBM25، ودمج النتيجتين بـReciprocal Rank Fusion. النتيجة: الكود الغريب زي `NR-AX6` يلاقيه، والسؤال بصياغة تانية برضه يلاقيه.
4. **إجابة قابلة للتبديل** (`rag/llm.py`): OpenAI لو حطيت مفتاح، أو Ollama محلي مجاني، أو وضع استخراجي بدون أي موديل وبدون مفتاح، وبيقتبس أقرب مقطع مع ذكر المصدر.
5. **واجهة Streamlit** (`app.py`) و**أداة سطر أوامر** (`cli.py`) و**اختبارات** (`tests/`) و**تقييم** (`eval/run_eval.py`).

### التشغيل

```bash
pip install -r requirements.txt
streamlit run app.py
# أو من غير واجهة
python cli.py "كام يوم إجازة سنوية؟"
python -m pytest -q
python eval/run_eval.py
```

المشروع بيشتغل من غير أي مفتاح ومن غير أي مكتبة خارجية للاسترجاع، عشان أي حد يستنسخ الريبو ويجربه في دقيقة.

### نتائج التقييم

16 سؤال على المستندين التجريبيين: `hit@1` = 94%، `hit@3` = 100%، و`MRR` = 0.969.

### حدود المشروع

- الاسترجاع الافتراضي لفظي، فالسؤال اللي مالوش أي كلمات مشتركة مع المستند ممكن ميتلاقاش إلا لو شغّلت مُضمِّن كثيف (`EMBEDDING_PROVIDER=sentence-transformers`).
- بيقرأ `.md` و`.txt` بس، مفيش PDF أو Word أو OCR لسه.
- وضع الاستخراج بيقتبس مقطع كامل، مش بيصيغ إجابة، وممكن يقتبس قسم كامل لو السؤال ضيق.
- مش جاهز للإنتاج: مفيش صلاحيات ولا تسجيل دخول، والفهرس في الذاكرة.
