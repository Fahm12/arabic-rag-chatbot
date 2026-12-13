# Arabic RAG Chatbot

A retrieval-augmented question answering app for **Arabic company documents**. You ask a question in Arabic, it finds the right passage in the documents and answers from that passage only, with a citation to the section it came from.

Built as a small, readable reference implementation: about 2,900 lines of Python including tests and the evaluation suite, no framework, and a retrieval core that runs on the standard library alone.

**العربية:** شرح المشروع بالعربي في نهاية هذا الملف ([اضغط هنا](#بالعربي)).

## Contents

- [What it does](#what-it-does)
- [Why Arabic needs its own pipeline](#why-arabic-needs-its-own-pipeline)
- [How it works](#how-it-works)
- [Quickstart](#quickstart)
- [Configuration](#configuration)
- [Example questions and answers](#example-questions-and-answers)
- [Evaluation](#evaluation)
- [How to explain this in an interview](#how-to-explain-this-in-an-interview)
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
- Ships a **Streamlit UI**, a **CLI**, a **test suite**, a **GitHub Actions pipeline** and an **evaluation suite**: 54 labelled questions, 10 questions the corpus cannot answer, three comparison sweeps, and the numbers written below.

The demo corpus is five fictional documents in `data/`: an HR policy, a product catalog, a purchasing policy, a customer-support guide and an e-invoicing guide for a made-up company, so anyone can clone the repo and run it end to end.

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
| `ABSTAIN_COVERAGE` | `0.0` | Refuse when the best passage covers less of the question than this (0 disables) |
| `ABSTAIN_BM25` | `0.0` | Refuse when the best passage scores below this BM25 value (0 disables) |
| `DATA_DIR` | `data` | Folder with the documents |
| `INDEX_CACHE_DIR` | `.index` | Where the index cache lives (safe to delete) |

The index is cached and keyed by a hash of the document contents plus the retrieval settings, so editing a document rebuilds it and reusing it costs nothing.

## Example questions and answers

Real output from `python cli.py`, with `LLM_PROVIDER=extractive` (no API key). The source list is trimmed here; the CLI prints all four retrieved passages with their scores.

**س: الضمان بتاع شاشة نيل فيو 27 كام شهر؟**

```
حسب المستندات المتاحة:

**الشاشات والملحقات** [1]

- شاشة نيل فيو 27، الكود NV-27Q: دقة QHD، معدل تحديث 165 هرتز، منفذ USB-C بقدرة 65 واط. السعر 8,750 جنيه، والضمان 36 شهرًا.
- شاشة نيل فيو 24، الكود NV-24F: دقة Full HD، معدل تحديث 100 هرتز. السعر 4,600 جنيه، والضمان 24 شهرًا.
- راوتر نيل نت 6، الكود NR-AX6: دعم Wi-Fi 6، تغطية حتى 120 مترًا مربعًا، 4 منافذ شبكة. السعر 2,300 جنيه، والضمان 12 شهرًا.
- قاعدة شحن نيل باور، الكود NP-65W: شاحن USB-C بقدرة 65 واط. السعر 950 جنيه، والضمان 12 شهرًا.

_(إجابة مستخرجة من النصوص مباشرة، بدون نموذج لغوي)_

المصادر:
  [1] كتالوج منتجات وأسعار شركة النيل للتقنية › الشاشات والملحقات
```

**س: إيه شروط السداد والخصم لو دفعت بدري؟**

```
حسب المستندات المتاحة:

**شروط السداد** [1]

- الشرط القياسي هو 30 يومًا من تاريخ الفاتورة. من يدفع خلال 10 أيام يحصل على خصم 2% من قيمة الفاتورة. الدفعة المقدمة لا تتجاوز 20% من قيمة أمر الشراء، ولا تُصرف إلا لمورد لديه أمر شراء معتمد، والباقي يُسدد بعد الاستلام.

المصادر:
  [1] سياسة المشتريات وإدارة الموردين — شركة النيل للتقنية › شروط السداد
```

**س: عندكم شحن مجاني؟** (a question the documents cannot answer, and a failure the evaluation counts)

```
حسب المستندات المتاحة:

**الإلغاء والتعديل** [1]

- يجوز تعديل أمر الشراء قبل الشحن بموافقة نفس مستوى الاعتماد الذي اعتمده أصلًا. بعد الشحن لا يُلغى الأمر إلا بموافقة مدير المشتريات والمدير المالي، وتُسجل أي تكلفة إلغاء على القسم الطالب.
```

That last one is the honest state of the system: the word `الشحن` is in the documents, so a lexical retriever finds a passage containing it and the answerer presents it as an answer. Nothing here is invented, and the citation is real, but the question was not answered. This is the behaviour the evaluation records as **0 of 10 unanswerable questions refused**, and it is why a verifier is first on the roadmap.

Extractive mode quotes the best passage instead of inventing an answer, and labels a weak match as a weak match. With `LLM_PROVIDER=openai` or `ollama` the same retrieved passages go to a model with this system prompt (`rag/llm.py`):

```
أنت مساعد داخلي يجيب بالعربية الفصحى المبسطة اعتمادًا على مستندات الشركة المرفقة فقط.

القواعد:
1. استخدم المعلومات الموجودة في «المستندات» فقط. لا تعتمد على معرفة خارجية.
2. بعد كل معلومة اكتب رقم المصدر بين قوسين مربعين، مثل [1] أو [2].
3. لو الإجابة غير موجودة في المستندات، اكتب بالحرف: «المعلومة غير موجودة في المستندات المتاحة»...
```

## Evaluation

`eval/` measures three things with numbers: does retrieval find the right section, does the answer contain the right facts, and does the answer stay inside the text it cites.

**The question set** (`eval/questions.jsonl`) is 54 answerable questions across the five documents, plus 10 questions the corpus cannot answer. Every answerable question records the document, the section that must answer it, and the facts the answer has to contain (a number, a product code, a rule). `eval/dataset.py` checks that every gold section exists before any number is printed, so a label that drifts from the documents fails loudly instead of quietly scoring as a retrieval miss.

```bash
python eval/run_eval.py --json     # headline table + reports/eval_summary.json
python eval/compare_chunking.py    # chunker and chunk-size sweep
python eval/compare_retrievers.py  # vectors vs BM25 vs fusion weight
python eval/abstention_curve.py    # what refusing to answer costs
python eval/make_figures.py        # the two figures below
```

### Headline numbers

| Metric | Value | What it measures |
| --- | --- | --- |
| hit@1 | 83% (45/54) | the gold section is the first result |
| hit@3 | 96% (52/54) | the gold section is in the top three |
| MRR | 0.898 | average 1/rank of the gold section |
| recall@4 | 96% | share of the gold section's chunks inside the four retrieved |
| precision@4 | 24% | share of the four retrieved chunks from the gold section (a section averages one chunk, so 25% is the ceiling) |
| answer term coverage | 85% (46/54) | answers containing every gold fact |
| citation accuracy | 83% (45/54) | answers citing the gold section |
| answer sentences supported by the cited text | 100% | sentence-level grounding check |
| numbers in answers that are absent from the cited text | 0 | hard hallucination check |
| correct refusals on the 10 unanswerable questions | 0/10 | abstention behaviour |
| median latency | 1.3 ms | retrieval plus answer, single process |

Two numbers I would not hide: **0 of 10 unanswerable questions are refused**, and **9 of 54 answers miss a gold fact**.

### Why the unanswerable questions are not refused

The pipeline can refuse (`ABSTAIN_COVERAGE`), and the sweep shows why it ships off:

| coverage threshold | unanswerable refused | answerable refused | wrong but answered |
| --- | --- | --- | --- |
| 0.0 (shipped) | 0/10 | 2 | 9 |
| 0.3 | 2/10 | 3 | 9 |
| 0.4 | 3/10 | 6 | 7 |
| 0.5 | 3/10 | 10 | 5 |
| 0.6 | 6/10 | 22 | 2 |

Every threshold that catches an unanswerable question also refuses real ones: at 0.6 the pipeline refuses 6 of the 10 unanswerable questions and 22 of the 54 answerable ones. The reason is in the data. The unanswerable questions are near misses ("كام سعر نيل بوك برو 16؟" when the catalog has a Studio 16), so a lexical confidence score rates them as confidently as a real question. A lexical gate cannot separate "close but absent" from "present". Shipping one would trade wrong answers for refusals without knowing which costs more. What would work is a verifier that reads the passage and the question together, which is the next step and is listed in the roadmap instead of pretended.

### Where the answers lose facts

9 of 54, in four patterns:

- **Sibling sections that share vocabulary.** `q01` (annual leave) retrieves the sick-leave section first, because both sections contain `إجازة`, `يوم` and `سنوي`. `q04` (sick leave) retrieves maternity leave. The right passage is at rank 2, so the four-chunk context the app sends still contains it, but the cited source is wrong and the answer quotes the wrong section.
- **A new document outbidding an old one.** `q17` (are software products returnable) now retrieves the customer-support returns policy instead of the product catalog's, because both sections exist after the corpus grew from two documents to five.
- **Questions phrased without the document's vocabulary.** `q13` ("what do I commit to if I take an expensive course") never says `تعهد` or `بقاء`, and `q22` ("can I pay in instalments") never says `تقسيط`. Both miss entirely.
- **Time questions spread across sections.** `q46` and `q54` (e-invoicing deadlines) belong to `المواعيد الزمنية` and `الفاتورة المرتجعة والمرفوضة`, and the retriever lands one section off.

### What the sweeps changed

**Retriever weighting.** Equal-weight RRF, the textbook default, scored hit@1 80%. BM25 alone scored 83%. The vector branch was over-weighted, so the shipped weight is now 0.5: hit@1 83%, MRR 0.898. The gain is two questions out of 54, which is inside the noise of a set this size. It is a tie broken toward the simpler explanation, not a proven improvement.

| ranking | hit@1 | hit@3 | MRR |
| --- | --- | --- | --- |
| vector only | 80% | 93% | 0.871 |
| BM25 only | 83% | 96% | 0.900 |
| RRF, vector weight 1.0 | 80% | 96% | 0.877 |
| RRF, vector weight 0.75 | 83% | 96% | 0.895 |
| **RRF, vector weight 0.5 (shipped)** | **83%** | **96%** | **0.898** |
| RRF, vector weight 0.25 | 83% | 96% | 0.898 |

![Retrieval quality by ranking strategy](docs/figures/retriever_comparison.png)

**Chunking: a null result, reported as one.** This README used to claim that sentence-aware chunking beats fixed windows. On this corpus it does not:

| chunker | max chars | chunks | hit@1 | MRR | term coverage |
| --- | --- | --- | --- | --- | --- |
| character windows | 250 | 58 | 85% | 0.907 | 85% |
| character windows | 300 | 52 | 85% | 0.904 | 85% |
| sentence-aware | 250 | 64 | 85% | 0.904 | 87% |
| sentence-aware | 300 | 53 | 85% | 0.907 | 87% |
| sentence-aware | 600 (shipped) | 43 | 83% | 0.898 | 85% |
| sentence-aware | 1200 | 43 | 83% | 0.898 | 85% |

Two things are true at once. Section length, not sentence boundaries, sets the chunk count here: the demo sections are three to five bullets long, so every budget from 450 characters up produces the same 43 chunks. And smaller chunks do slightly better than the shipped 600 (85% against 83%), because a tighter passage competes with fewer neighbours.

The chunker still earns its place for different reasons: it never cuts a sentence, it keeps the heading with the passage (which is what makes a citation readable), and at a 150-character budget it degrades more gracefully than character windows at the same budget (80% against 83% hit@1, but with 111 chunks against 93). The honest summary is that on this corpus the choice of chunker moved retrieval by less than the choice of chunk size.

![hit@1 and MRR by chunk budget](docs/figures/chunking_comparison.png)

### What is not measured

- The extractive answerer quotes text, so faithfulness is 100% by construction. The check exists to catch a model that drifts, not to praise the quoter.
- One corpus, five documents, one language register. 96% hit@3 here is not a claim about a real document set.
- Latency is one process on one machine with the index in memory.

## How to explain this in an interview

The short version, in words you can say out loud:

- "I built a RAG system for Arabic company documents, then built the evaluation for it, because a demo that answers three questions well proves nothing."
- "The test set is 54 questions, each with the section and the exact fact the answer has to contain, plus 10 questions the documents cannot answer, so I can measure wrong answers and refusals separately."
- "Retrieval finds the right section first 83% of the time and in the top three 96%. I compared three ranking strategies and two chunkers. The chunker made no measurable difference on this corpus and I wrote that down instead of claiming a win."
- "The interesting failure is that the system never refuses. I tried a confidence threshold and it refuses real questions as fast as unanswerable ones, because my unanswerable questions are near misses. The fix is a verifier model, not a better threshold."
- "The answer layer checks every sentence against the text it cites, and every number against the source. That is the check that matters once a real model writes the answer instead of quoting it."

If they ask what comes next: a multilingual dense embedder, a cross-encoder reranker on the fused candidates, and a verifier in front of the abstention decision. All three are measurable with the harness that already exists.

## Design decisions and trade-offs

- **TF-IDF by default instead of a dense model.** A dense model gives better paraphrase matching, but it needs `torch`, a model download, and a GPU or patience. The built-in TF-IDF keeps the demo runnable with zero dependencies and makes retrieval behavior explainable in a code review. The embedder interface is one class, so `EMBEDDING_PROVIDER=sentence-transformers` swaps it in.
- **Hybrid retrieval instead of one scorer.** Vector search handles wording changes, BM25 handles exact codes and amounts. RRF means the two do not need score calibration, which also makes swapping embedders safe. The vector branch is weighted 0.5 rather than 1.0 because the sweep in `eval/compare_retrievers.py` showed equal weighting cost two questions on hit@1.
- **Sentence-aware chunking instead of fixed windows.** Fixed windows cut Arabic sentences and separate a fact from its subject. Packing whole sentences costs a slightly uneven chunk size and buys readable, citable passages. It did not improve retrieval on this corpus (see [Evaluation](#evaluation)); it is kept for the citation quality, and the eval says so.
- **Extractive fallback instead of a hard failure.** A demo that crashes without an API key is a demo nobody runs. The fallback quotes the best passage, keeps the citation, and says plainly that no model was involved.
- **Context budget.** `MAX_CONTEXT_CHARS` trims the retrieved chunks before the prompt is built, so a long document cannot silently blow up the token bill.
- **No abstention gate by default.** Refusing to answer is a product decision, not a tuning constant. The gate exists and the curve is measured, but every threshold that catches an unanswerable question on this corpus also refuses real ones, so it ships off until a verifier can make the call.

## Limitations

- Retrieval is lexical by default: a question that shares no vocabulary with the documents (`الشغل من البيت` vs `العمل عن بُعد`) can miss unless the dense embedder is enabled.
- Only `.md` and `.txt` are loaded. No PDF, DOCX or scanned-image OCR yet, and Arabic PDFs usually need OCR.
- The chunker assumes markdown headings for section structure. Plain text still works but loses the heading signal.
- Extractive mode quotes a passage, it does not compose an answer, and it can quote a whole section when the question is narrow.
- Single-user demo: no auth, no per-document permissions, in-memory index, no streaming.
- The evaluation set is 54 hand-written questions plus 10 unanswerable ones on a small synthetic corpus. It measures retrieval, answer facts and citation correctness. Faithfulness is only meaningful once a model writes the answer instead of quoting it, and the check for it is in place but unexercised.

## Roadmap

- PDF and DOCX loaders, plus Arabic OCR for scans.
- Default to a multilingual dense embedder with a small cross-encoder reranker on top of the fused candidates.
- A verifier in front of the abstention decision: score the passage against the question instead of scoring word overlap.
- A cross-encoder reranker on the fused candidates, measured with the same harness.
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
├── data/                      five fictional documents (demo corpus)
│   ├── hr_policy_ar.md        HR policy
│   ├── products_catalog_ar.md product catalog and prices
│   ├── purchasing_policy_ar.md purchasing and suppliers
│   ├── customer_service_ar.md support, returns, warranty
│   └── e_invoice_faq_ar.md    e-invoicing rules
├── eval/
│   ├── questions.jsonl        54 labelled questions + 10 unanswerable
│   ├── dataset.py             loading and checking the labels
│   ├── metrics.py             hit@k, MRR, recall, grounding, abstention
│   ├── harness.py             shared index building for the sweeps
│   ├── run_eval.py            the headline suite
│   ├── compare_chunking.py    chunker and chunk-size sweep
│   ├── compare_retrievers.py  vectors vs BM25 vs fusion weight
│   ├── abstention_curve.py    refusals against wrong answers
│   └── make_figures.py        the figures in this README
├── reports/                   generated numbers (CSV + JSON, committed)
├── docs/figures/              generated plots
├── .github/workflows/ci.yml   tests + every sweep on each push
└── tests/                     47 tests: normalization, chunking, retrieval, pipeline, metrics
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

47 tests cover the parts that break silently: Arabic normalization and stemming, sentence splitting (including decimal numbers and bullet lines), chunk budgets and overlap, heading attachment, index save/load and cache invalidation, retrieval accuracy on the demo corpus, citation numbering, the no-key fallback path, unknown-provider errors, and every metric function the evaluation suite depends on (each one is checked on a hand-built example, so a change in the arithmetic cannot slip into a README number).

`.github/workflows/ci.yml` runs the tests and all four evaluation scripts on every push and keeps the generated reports as build artifacts.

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

54 سؤال على خمسة مستندات، و10 أسئلة المستندات مش قادرة تجاوب عليها:

| المقياس | القيمة |
| --- | --- |
| `hit@1` | 83% (45 من 54) |
| `hit@3` | 96% (52 من 54) |
| `MRR` | 0.898 |
| الإجابة فيها كل الأرقام المطلوبة | 85% (46 من 54) |
| الإجابة بتستشهد بالقسم الصح | 83% (45 من 54) |
| أرقام في الإجابة مش موجودة في النص المستشهد بيه | 0 |
| رفض الإجابة على الأسئلة اللي ملهاش إجابة | 0 من 10 |

الرقمين الأخيرين هما أهم حاجة في التقييم: النظام ما بيرفضش أي سؤال من العشرة اللي المستندات مش بتجاوب عليها، و9 إجابات من 54 بتفوّت رقم مطلوب. جرّبت حد ثقة يخلي النظام يرفض، ولقيت إن أي حد بيوقف أسئلة ملهاش إجابة بيوقف كمان أسئلة ليها إجابة بنفس المعدل تقريبًا، فسبته مقفول وكتبت المنحنى كامل في الـREADME بدل ما أختار رقم يبان حلو.

الحل الحقيقي إن يبقى فيه موديل تحقق (verifier) يقرأ المقطع والسؤال مع بعض، وده مكتوب في الـroadmap.

### حدود المشروع

- الاسترجاع الافتراضي لفظي، فالسؤال اللي مالوش أي كلمات مشتركة مع المستند ممكن ميتلاقاش إلا لو شغّلت مُضمِّن كثيف (`EMBEDDING_PROVIDER=sentence-transformers`).
- بيقرأ `.md` و`.txt` بس، مفيش PDF أو Word أو OCR لسه.
- وضع الاستخراج بيقتبس مقطع كامل، مش بيصيغ إجابة، وممكن يقتبس قسم كامل لو السؤال ضيق.
- مش جاهز للإنتاج: مفيش صلاحيات ولا تسجيل دخول، والفهرس في الذاكرة.
