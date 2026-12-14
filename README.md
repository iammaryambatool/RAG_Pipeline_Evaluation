# RAG Eval Pipeline: measuring whether a RAG system retrieves the right documents

[![tests](https://github.com/iammaryambatool/RAG_Pipeline_Evaluation/actions/workflows/ci.yml/badge.svg)](https://github.com/iammaryambatool/RAG_Pipeline_Evaluation/actions/workflows/ci.yml)

A multi-agent retrieval-augmented-generation (RAG) pipeline **plus the automated test harness around it**.
It answers questions about 22 public VA.gov health-care pages, and, more importantly, it can _prove_ how well the retriever works: 88 golden questions, five deterministic ranking metrics, an LLM-as-judge layer, and side-by-side comparison of retriever configurations.

![Overview](docs/images/overview.svg)

> Independent portfolio project. The pipeline answers from public US-government web pages; it is not a production system and not medical or benefits advice.

## Problem

Teams ship RAG chatbots and then change chunk sizes, `top_k`, prompts or re-rankers by gut feeling. Nobody can say whether the change helped, and regressions are found by users.
This project shows the QA side of that problem: a repeatable, mostly free, regression-friendly way to score retrieval and answer quality.

## What it does

- **Three-agent pipeline** (`rag/`): a _query agent_ rewrites the question, a _retriever agent_ runs vector search and (optionally) has Claude grade and re-rank the candidates, an _answer agent_ answers only from the retrieved chunks and cites `[doc_id]`.
- **Two retrieval modes**: `vector` (deterministic, free, no LLM) and `agentic` (query rewrite + Claude re-rank).
- **Deterministic retriever tests**: Hit@k, Recall@k, Precision@k, MRR and nDCG@k against a golden set, with configurable pass thresholds.
- **LLM-as-judge tests** (DeepEval, Claude as judge): contextual precision / recall / relevancy, faithfulness, answer relevancy.
- **Unanswerable-question checks**: 6 golden questions whose answers are _not_ in the corpus; the system must say so instead of inventing an answer.
- **Offline unit + integration suites** (76 tests, no API key, no network) covering chunking, metrics, config and input validation, caching, and failure/recovery paths with a scripted LLM.
- **Config comparison** with promptfoo: questions × retriever setups in one grid.
- **Observability**: every agent step is a Langfuse span; evaluation scores are attached to traces. Tracing switches itself off when no keys are set.

## Architecture

```mermaid
flowchart LR
    Q["Query agent<br/>rewrites question"] --> R["Retriever agent<br/>vector search + Claude re-rank"] --> A["Answer agent<br/>answers from chunks,<br/>cites doc ids"]
    R <--> IX[("Local embedding index<br/>.cache/*.npz")]
    DOCS[("data/docs<br/>22 pages")] --> IX
    GOLD[("Golden set<br/>88 questions")] --> T["pytest, DeepEval, promptfoo"]
    A --> T
    Q & R & A -. traces and scores .-> LF[("Langfuse")]
```

More diagrams (request sequence, failure handling, evaluation data flow, index building): **[docs/architecture.md](docs/architecture.md)**.

## Tech stack

| Concern              | Tool                                                                                |
| -------------------- | ----------------------------------------------------------------------------------- |
| Language             | Python 3.11                                                                         |
| LLM (agents + judge) | Anthropic Claude via the official SDK (model IDs configurable in `.env`)            |
| Embeddings           | all-MiniLM-L6-v2 (ONNX, bundled with `chromadb`), run locally, no embedding API key |
| Vector search        | exact cosine similarity in NumPy, cached on disk                                    |
| Tracing              | Langfuse                                                                            |
| Tests                | pytest, DeepEval, promptfoo                                                         |
| CI                   | GitHub Actions (offline suites)                                                     |

## How it works

1. **Ingest.** `scripts/fetch_urls.py` turns web pages into markdown. Documents are split on headings, then windowed (`CHUNK_SIZE` / `CHUNK_OVERLAP`) and each chunk gets its document title prefixed. The index is cached in `.cache/` under a name that includes a hash of the corpus, so editing a document rebuilds the index automatically.
2. **Query agent.** Agentic mode asks Claude for 1-3 short search queries and always keeps the original wording too. Vector mode just uses the question.
3. **Retriever agent.** Searches every query, keeps each chunk once with its best similarity, then (agentic mode) asks Claude to grade each candidate 0-3. Grade-0 chunks are dropped, the rest sorted by grade then similarity, and the top `TOP_K` kept.
4. **Answer agent.** Claude answers using only those excerpts and cites `[doc_id]`. With no chunks it returns "I couldn't find that in the documentation." without an API call.
5. **Evaluate.** The golden set (`data/golden/golden_set.yaml`) is the single source of truth for pytest, DeepEval and promptfoo.

## Setup

Requires Python 3.11 and (only for promptfoo) Node.js.

```bash
git clone <this repo> && cd rag-eval-pipeline
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
npm install                        # optional, installs promptfoo
cp .env.example .env               # Windows: copy .env.example .env
```

> `requirements.txt` pins `onnxruntime==1.20.1` and `chromadb==0.6.3` because newer versions crashed on the Windows 11 build this was developed on (see _Known limitations_).

### Configuration (`.env`)

| Variable                                                             | Needed for                         | Default / note                                                     |
| -------------------------------------------------------------------- | ---------------------------------- | ------------------------------------------------------------------ |
| `ANTHROPIC_API_KEY`                                                  | agentic mode, answers, judge tests | not needed for the offline suites or vector-mode retriever tests   |
| `AGENT_MODEL`, `JUDGE_MODEL`                                         | model selection                    | `claude-opus-5-5`                                                  |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL`    | tracing                            | optional; tracing is off if keys are absent                        |
| `RAG_DISABLE_TRACING=1`                                              | force tracing off                  | used by CI and the report script                                   |
| `RETRIEVAL_MODE`                                                     | `vector` or `agentic`              | `agentic`                                                          |
| `TOP_K`, `CHUNK_SIZE`, `CHUNK_OVERLAP`                               | retrieval                          | 5, 800, 100 (validated at startup; bad values raise `ConfigError`) |
| `MIN_HIT_RATE`, `MIN_RECALL`, `MIN_PRECISION`, `MIN_MRR`, `MIN_NDCG` | retriever test thresholds          | 0.9, 0.8, 0.3, 0.7, 0.7                                            |
| `JUDGE_THRESHOLD`                                                    | DeepEval pass mark                 | 0.7                                                                |

`.env` is git-ignored. `.env.example` contains placeholders only.

## Running it

```bash
python chat.py --show-chunks                    # interactive: queries, retrieved chunks, answer, trace link
python chat.py --mode vector --top-k 3          # no re-rank, no query rewrite
```

### Example (real output, vector mode, `top_k=3`; retrieval only)

```text
Q: What do I pay to see a specialist or get an MRI at VA?
  #1 va-gov-health-care-copay-rates#7  sim=0.5983
  #2 va-gov-health-care-after-you-apply#3  sim=0.5334
  #3 va-gov-health-care-copay-rates#4  sim=0.5238
```

The expected document (`copay-rates`) is ranked first. The golden entry for this question (`va26`) expects the answer "$50 for specialty care visits and $50 for specialty tests such as MRI or CT scans."

## Running the tests

| Command                                                                  | What it checks                                                                                                        | Cost                                              |
| ------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| `python -m pytest tests/unit tests/integration`                          | 76 offline tests: metrics, chunking, config/input validation, index cache, pipeline failure and recovery, LLM wrapper | free, ~2 s, no key                                |
| `RETRIEVAL_MODE=vector python -m pytest tests/test_retriever_metrics.py` | vector retrieval vs the 82 answerable golden questions                                                                | free, needs the one-time embedding-model download |
| `python -m pytest tests/test_retriever_metrics.py`                       | same, with the agentic retriever                                                                                      | ~2 Claude calls per question                      |
| `python -m pytest -m live tests/test_unanswerable_live.py`               | system declines the 6 unanswerable questions                                                                          | ~3 calls per question                             |
| `python -m pytest -m judge`                                              | DeepEval LLM-as-judge on full answers                                                                                 | ~10+ calls per question                           |
| `npm run pf:free` then `npm run pf:view`                                 | promptfoo grid: 3 vector setups, metrics only                                                                         | free                                              |
| `npm run pf:retriever` / `pf:rag`                                        | promptfoo with LLM judge                                                                                              | paid                                              |

PowerShell: set variables with `$env:RETRIEVAL_MODE="vector"` before the command.
Regenerate the report with `python scripts/make_test_report.py` (runs only the free suites).

### Test results

Latest generated report: **[docs/TEST_REPORT.md](docs/TEST_REPORT.md)** (scenario, expected, actual, pass/fail for every test that ran).
![Offline tests: 76 passed](docs/images/tests-offline.png)
![Retriever metrics, vector mode](docs/images/retriever-vector.png)
![promptfoo comparison grid](docs/images/promptfoo-grid.png)
![CI passing on GitHub Actions](docs/images/ci-green.png)
![Langfuse: traced agent steps for a retrieval request](docs/images/langfuse-trace.png)

Run on 2026-12-14, Python 3.11, Windows:

| Suite                                                                            | Result                                                              |
| -------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| Offline unit + integration                                                       | 76 passed                                                           |
| Retriever, **vector mode**, 82 answerable questions, `top_k=5`, `chunk_size=800` | 81/82 questions find an expected document; aggregate thresholds met |

| Metric (vector mode, all 82 questions) | Score | Minimum |
| -------------------------------------- | ----- | ------- |
| Hit@5                                  | 0.988 | 0.9     |
| Recall@5                               | 0.970 | 0.8     |
| Precision@5                            | 0.700 | 0.3     |
| MRR                                    | 0.932 | 0.7     |
| nDCG@5                                 | 0.935 | 0.7     |

**The one failing question is kept on purpose.** `va15` ("Which form do I use if I need extended care like adult day healthcare or respite care?") retrieves `copay-rates` and `caregiver-benefits` chunks, not `how-to-apply`, which contains the form. It is a concrete example of the vocabulary-mismatch problem that the agentic query rewrite and re-rank are meant to address.

**Agentic vs vector: pilot only.** On an earlier 10-question pilot subset (`va02, va10, va15, va16, va26, va34, va43, va59, va68, va73`; saved in the git-ignored `reports/` folder) the agentic retriever scored Hit 1.0 / Recall 1.0 / MRR 1.0 against vector mode's Hit 0.9 / Recall 0.8 / MRR 0.8 (chunk size 800). Ten questions is too few to generalise, and the full 82-question agentic comparison has not been run yet. DeepEval on the same 10 answers: faithfulness 1.00, contextual recall 0.97, contextual precision 0.99, answer relevancy 0.95, contextual relevancy 0.51 (many retrieved chunks are only partly on-topic).

### What the metrics mean

Computed on document IDs in rank order, each document counted once (`evals/metrics.py`).

| Metric      | Question it answers                                 |
| ----------- | --------------------------------------------------- |
| Hit@k       | Was at least one correct document in the top k?     |
| Recall@k    | What share of the correct documents was found?      |
| Precision@k | What share of the returned documents was correct?   |
| MRR         | How high was the first correct document (1 / rank)? |
| nDCG@k      | How good is the whole ranking?                      |

## Error handling

- Config and inputs are validated up front: bad `RETRIEVAL_MODE`, `TOP_K`, chunk sizes, or empty/oversized questions raise clear errors before any API call.
- Claude calls use SDK retries with backoff (4), a 120 s timeout, and server-side refusal fallbacks.
- If the query rewrite or the re-rank call fails, the pipeline logs a warning and degrades to plain vector search instead of failing; partial or out-of-range grades are handled.
- A refusal or truncated response raises `LLMRefusal` / `LLMTruncated`; the chat loop reports the error and keeps running.

See the flow chart in [docs/architecture.md](docs/architecture.md#3-failure-handling-and-recovery).

## Known limitations

- The corpus is 22 pages; results do not say how this scales. Search is exact brute-force NumPy, which is fine for thousands of chunks, not millions.
- Retrieval is scored at **document level**, not chunk level.
- The agentic-vs-vector comparison on all 82 questions has not been run; only the 10-question pilot above exists.
- Faithfulness and relevancy scores depend on Claude acting as judge and vary slightly between runs.
- The offline integration tests mock the LLM; they verify control flow and error handling, not answer quality. Quality is covered by the paid suites.
- The CI workflow runs the offline suites only.
- Windows note: on the Windows 11 build used for development, `onnxruntime` 1.32, `chromadb` 1.x and Chroma 0.6's hnswlib index crashed with access violations. That is why `onnxruntime` is pinned, Chroma is used only for its embedding model, and search is plain NumPy.
- VA.gov content changes over time (fetched 2026-11-27); expected answers should be re-checked periodically. Content is public US-government information.

## Project layout

```
rag/            config, store (chunking, index), agents, pipeline, llm wrapper, tracing
evals/          deterministic metrics, golden-set loader, Claude judge for DeepEval
tests/unit/         pure-function tests
tests/integration/  mocked-LLM and fake-embedder tests
tests/*.py          retriever-metric, judge and live tests
promptfoo/      provider, grader, assertions, comparison configs
scripts/        fetch_urls.py, build_promptfoo_tests.py, make_test_report.py
data/docs/      markdown knowledge base      data/golden/  golden dataset
docs/           architecture.md, TEST_REPORT.md, portfolio material
```

## Future improvements

- Run and publish the full agentic-vs-vector comparison (and a chunk-size sweep) on all 82 questions.
- Chunk-level relevance labels, so chunking changes can be scored precisely.
- Hybrid BM25 + vector retrieval as an additional comparison column.
- Per-question cost and latency tracking from the usage already recorded in Langfuse.
- A CI regression gate on vector-mode metrics.
