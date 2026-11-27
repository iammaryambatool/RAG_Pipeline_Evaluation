# RAG Eval Pipeline

A small multi-agent RAG pipeline, built to **test the retriever**: does it return the right documents for a question?

```
question ─▶ Query agent ─▶ Retriever agent ─▶ Answer agent ─▶ answer + citations
            (rewrites into   (vector search,    (answers only from
             search queries)  Claude re-ranks)   retrieved chunks)
                     └──────── every step traced in Langfuse ────────┘
```

| Part | Tool |
|---|---|
| Agents + LLM judge | Claude (`claude-opus-5-5`, configurable in `.env`) |
| Vector store | Local embeddings (all-MiniLM-L6-v2 ONNX, from chromadb) + exact NumPy cosine search, cached in `.chroma/` |
| Tracing | Langfuse (free cloud tier) |
| Deterministic retriever tests | pytest: Hit@k, Recall@k, Precision@k, MRR, nDCG |
| LLM-as-judge tests | DeepEval: contextual precision/recall/relevancy, faithfulness, answer relevancy |
| Config comparisons | promptfoo: side-by-side grid of retriever setups |

## Setup (once)

```powershell
cd C:\Users\maryambatool\source\repos\rag-eval-pipeline
.\.venv\Scripts\Activate.ps1          # venv already created; otherwise: python -m venv .venv; pip install -r requirements.txt
npm install                           # installs promptfoo
```

Fill in `.env` (copied from `.env.example`):
- `ANTHROPIC_API_KEY`
- `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` (cloud.langfuse.com → your project → Settings → API keys)

## 1. Add your documents

```powershell
python scripts/fetch_urls.py https://example.com/docs/page1 https://example.com/docs/page2
# or put one URL per line in urls.txt:
python scripts/fetch_urls.py urls.txt
```

Each page becomes `data/docs/<doc_id>.md`. The `doc_id` (file name without `.md`) is what the golden set refers to.
The vector index rebuilds by itself when the docs change. Delete the sample docs in `data/docs/` when you add your own.

## 2. Write the golden dataset

`data/golden/golden_set.yaml`: one entry per question.

```yaml
- id: q01
  question: How long do I have to get a full refund on an annual plan?
  expected_docs: [refund-policy]          # docs that MUST be retrieved
  expected_answer: Annual plans can be fully refunded within 30 days.
  tags: [single-doc]
```

Good golden sets mix: exact-wording questions, paraphrases, multi-doc questions, and questions whose answer is **not** in the docs.

## 3. Chat with it (backend only)

```powershell
python chat.py --show-chunks
```

Prints the search queries, the retrieved chunks with scores, the answer, and a Langfuse trace link.

## 4. Run the tests

| Command | What it checks | Cost |
|---|---|---|
| `$env:RETRIEVAL_MODE="vector"; pytest tests/test_retriever_metrics.py` | Plain vector search vs golden set | Free, offline |
| `pytest tests/test_retriever_metrics.py` | Agentic retriever (query rewrite + re-rank) | ~2 Claude calls per question |
| `pytest -m judge` | DeepEval LLM-as-judge on full answers | ~10+ Claude calls per question |
| `npm run pf:free` then `npm run pf:view` | promptfoo: 3 vector setups side by side, metrics only | Free, offline |
| `npm run pf:retriever` then `npm run pf:view` | promptfoo: compare 4 retriever setups side by side | metrics free, judge checks call Claude |
| `npm run pf:rag` then `npm run pf:view` | promptfoo: full pipeline, top-3 vs top-5 | calls Claude |

Results:
- pytest writes JSON reports to `reports/`.
- Scores are attached to each trace in Langfuse (`recall@5`, `mrr`, `deepeval.Faithfulness`, ...).
- promptfoo opens a local web grid with every question × every setup.

Thresholds live in `.env` (`MIN_RECALL`, `MIN_MRR`, `JUDGE_THRESHOLD`, ...).

## What the metrics mean

Using doc IDs in rank order, each doc counted once:

| Metric | Question it answers |
|---|---|
| Hit@k | Was at least one correct doc in the top k? |
| Recall@k | What share of the correct docs was found? |
| Precision@k | What share of the returned docs was correct? |
| MRR | How high was the first correct doc? (1 / rank) |
| nDCG@k | How good is the whole ranking? (correct docs near the top score more) |

DeepEval (Claude reads the chunks):
- **ContextualPrecision**: relevant chunks ranked above irrelevant ones.
- **ContextualRecall**: chunks contain everything the expected answer needs.
- **ContextualRelevancy**: how much retrieved text is on-topic.
- **Faithfulness**: the answer makes no claims the chunks don't support.
- **AnswerRelevancy**: the answer addresses the question.

## Project layout

```
rag/            pipeline code: config, store (chunking + Chroma), agents, pipeline, llm, tracing
evals/          metrics.py (deterministic), golden.py (loader), judge.py (Claude judge for DeepEval)
tests/          pytest suites
promptfoo/      provider.py (runs pipeline), grader.py (Claude judge), asserts/, retriever.yaml, rag.yaml
scripts/        fetch_urls.py, build_promptfoo_tests.py
data/docs/      markdown knowledge base
data/golden/    golden_set.yaml
```

## Notes

- `RETRIEVAL_MODE=vector` gives deterministic, repeatable results (good for regression tests).
  `agentic` adds Claude query rewriting + re-ranking (better quality, small run-to-run variation).
- Claude calls use server-side refusal fallbacks (`fallbacks="default"`), so a declined request is retried on a fallback model instead of failing.
- On this Windows build, several native libraries crash with an access violation: onnxruntime 1.32, chromadb 1.x, and Chroma 0.6's hnswlib index once a collection passes ~100 chunks.
  So onnxruntime is pinned to 1.20.1, and chromadb 0.6.3 is used only for its embedding model; search is plain NumPy (exact and deterministic).
- promptfoo gives each Python worker only 30 s to start, so `promptfoo/provider.py` and `grader.py` import the heavy libraries inside `call_api`.
- Telemetry from DeepEval, promptfoo and Chroma is switched off.
