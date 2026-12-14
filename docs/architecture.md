# Architecture

All diagrams describe what the code in this repository actually does. File references are given so you can check each claim.

## 1. System overview

```mermaid
flowchart LR
    subgraph Inputs
        URLS["URLs<br/>scripts/fetch_urls.py"] --> DOCS[("data/docs/*.md<br/>22 VA.gov pages")]
        GOLD[("data/golden/golden_set.yaml<br/>88 questions")]
    end

    subgraph Pipeline["rag/ : multi-agent pipeline"]
        direction LR
        Q["Query agent<br/>rewrites question"] --> R["Retriever agent<br/>vector search + re-rank"] --> A["Answer agent<br/>answers from chunks, cites doc ids"]
        STORE[("Embedding index<br/>.cache/*.npz")]
        R <--> STORE
    end

    DOCS --> STORE
    CLAUDE{{"Claude API<br/>rag/llm.py"}}
    Q -.-> CLAUDE
    R -.-> CLAUDE
    A -.-> CLAUDE

    subgraph Evaluation["Evaluation layers"]
        PY["pytest<br/>Hit, Recall, Precision, MRR, nDCG<br/>free, deterministic"]
        DE["DeepEval LLM judge<br/>faithfulness, context recall, ...<br/>paid"]
        PF["promptfoo grids<br/>compare retriever setups"]
    end

    GOLD --> PY & DE & PF
    Pipeline --> PY & DE & PF
    Pipeline -. traces .-> LF[("Langfuse")]
    PY & DE -. scores .-> LF
```

## 2. One request, step by step (agentic mode)

```mermaid
sequenceDiagram
    actor U as User / test
    participant P as RAGPipeline
    participant QA as Query agent
    participant RA as Retriever agent
    participant IX as Vector index
    participant C as Claude
    participant AA as Answer agent

    U->>P: ask(question)
    P->>P: validate_question (non-empty, max 2000 chars)
    P->>QA: run(question)
    QA->>C: "write 1-3 search queries" (structured output)
    C-->>QA: queries
    QA-->>P: [original question] + rewrites
    P->>RA: run(question, queries)
    loop each query
        RA->>IX: top max(2*top_k, 8) chunks by cosine similarity
    end
    RA->>RA: merge, keep best similarity per chunk
    RA->>C: "grade every candidate 0-3" (structured output)
    C-->>RA: grades
    RA->>RA: drop grade 0, sort by grade then similarity, keep top_k
    RA-->>P: ranked chunks
    P->>AA: run(question, chunks)
    AA->>C: "answer only from these excerpts, cite [doc_id]"
    C-->>AA: answer
    AA-->>U: answer + chunks + trace id
```

In `vector` mode the Query agent returns the question unchanged, the index returns `top_k` chunks, and Claude is not called until the Answer agent (or never, for `retrieve()` used by the retriever tests).

## 3. Failure handling and recovery

```mermaid
flowchart TD
    S([question]) --> V{"valid?<br/>non-empty, ≤ 2000 chars"}
    V -- no --> IQ[/"InvalidQuestion raised<br/>before any API call"/]
    V -- yes --> QR["Query rewrite call"]
    QR -- "API error" --> QF["log warning,<br/>search with the original question only"]
    QR -- ok --> SR["Vector search"]
    QF --> SR
    SR --> RR["Re-rank call"]
    RR -- "API error, or no usable grades" --> RF["log warning,<br/>keep vector order, relevance = None"]
    RR -- "partial grades" --> RP["ungraded candidates kept at relevance 1,<br/>out-of-range candidate numbers ignored"]
    RR -- "all grades are 0" --> R1["keep the single best chunk"]
    RR -- ok --> KEEP["drop grade 0, keep top_k"]
    RF --> ANS
    RP --> ANS
    R1 --> ANS
    KEEP --> ANS
    ANS["Answer call"] -- "no chunks" --> NF["returns 'I couldn't find that...' without calling Claude"]
    ANS -- refusal --> REF[/"LLMRefusal raised"/]
    ANS -- "max_tokens hit" --> TR[/"LLMTruncated raised"/]
    ANS -- ok --> OUT([answer + citations])
```

Every Claude call additionally goes through the SDK's retry with exponential backoff (`MAX_RETRIES = 4`) and a 120 s timeout (`rag/llm.py`), plus server-side refusal fallbacks (`fallbacks="default"`).
These paths are covered by `tests/integration/test_integration_pipeline.py` and `test_integration_llm_wrapper.py`.

## 4. Evaluation data flow

```mermaid
flowchart LR
    G[("golden_set.yaml<br/>id, question, expected_docs,<br/>expected_answer, tags")]
    G -->|"expected_docs not empty"| RET["pipeline.retrieve()"]
    G -->|"expected_docs empty = unanswerable"| LIVE["pipeline.ask()<br/>must say 'couldn't find that'<br/>pytest -m live"]
    RET --> DOCIDS["retrieved doc ids in rank order"]
    DOCIDS --> M["evals/metrics.py<br/>Hit@k, Recall@k, Precision@k, MRR, nDCG@k"]
    M --> T{"per-question: Hit = 1?<br/>aggregate vs MIN_* thresholds"}
    T --> REP[("reports/*.json")]
    T -. "score_trace" .-> LF[("Langfuse scores")]
    G --> ASK["pipeline.ask()"] --> J["DeepEval metrics<br/>judged by Claude (evals/judge.py)"]
    J --> REP
    G -->|"scripts/build_promptfoo_tests.py"| PFT["promptfoo/tests.generated.yaml"] --> GRID["promptfoo grid:<br/>questions × retriever setups"]
```

## 5. Index building and caching

```mermaid
flowchart LR
    MD["data/docs/*.md"] --> FM["strip front matter"] --> SEC["split on # headings,<br/>merge sections under 80 chars"] --> WIN["sliding window<br/>chunk_size / chunk_overlap,<br/>prefer paragraph or sentence breaks"] --> PFX["prefix doc title,<br/>id = doc_id#n"]
    PFX --> EMB["embed with local all-MiniLM-L6-v2<br/>L2-normalised"] --> NPZ[(".cache/docs_cs{size}_ov{overlap}_{corpus hash}.npz")]
    NPZ --> SRCH["exact cosine search<br/>vectors @ query"]
```

The cache file name contains a hash of the document contents and the chunk settings, so editing a document or changing chunking builds a new index automatically (tested in `tests/integration/test_integration_store.py`).
