# Upwork portfolio case study (copy-paste material)

This file is for you, not for the repository's visitors. Paste the sections into your Upwork portfolio item. Everything below is true of the code as it stands; the "Results" section only uses numbers that were actually measured (see `docs/TEST_REPORT.md`). Update it if you run the larger comparison.

## Title options

1. **Automated QA for a RAG chatbot: measuring retrieval quality with 88 golden questions**
2. **RAG Evaluation Pipeline: Claude agents, deterministic retrieval metrics and LLM-as-judge tests**
3. **Regression testing for AI search: a test harness that tells you if your RAG got better or worse**

## Short description (for the portfolio card, ~300 characters)

An independently built RAG pipeline with a complete automated-testing harness: 88 golden questions, five ranking metrics, LLM-as-judge checks, 76 offline unit/integration tests, failure-recovery tests, CI, and Langfuse tracing. It shows how to prove an AI feature works instead of guessing.

## Business problem

Companies add AI chatbots over their documents, then tweak chunk sizes, prompts or re-rankers without any way to tell whether answers got better or quietly got worse. Wrong answers reach customers, and nobody can say when they started. The cost shows up as support tickets, lost trust and endless manual spot-checking.

## What I built (independent project, not client work)

A small multi-agent RAG system over 22 public VA.gov health-care pages, and, as the main deliverable, the test harness around it:

- A reproducible **golden dataset** (88 questions: single-document, multi-document, numeric, paraphrased, and 6 questions that are deliberately *unanswerable*).
- **Deterministic retrieval metrics** (Hit, Recall, Precision, MRR, nDCG) with pass/fail thresholds, so a change to chunking or ranking is judged by numbers in seconds, for free.
- **LLM-as-judge tests** (faithfulness, context recall, answer relevancy) for the parts a metric cannot see, kept separate because they cost money.
- **Offline unit and integration tests** (76) with a scripted LLM and a fake embedder: input validation, chunking edge cases, cache invalidation, API refusal/timeout/partial-output recovery. They run in CI with no API key.
- **Graceful degradation**: if the query-rewrite or re-rank call fails, the system falls back to plain vector search and logs a warning rather than failing the request.
- **Observability**: every agent step traced in Langfuse, evaluation scores attached to each trace.
- **Configuration comparison** in promptfoo: every question against every retriever setup in one grid.

## Technical approach

I treated the retriever as a component to be tested on its own, separate from the answer generator, because most RAG failures start with retrieving the wrong passages. The pipeline is a fixed workflow of three agents (code decides the order), which keeps each step observable and testable. The golden set is the single source of truth for pytest, DeepEval and promptfoo. Deterministic checks run on every change; paid LLM-judged checks are opt-in. While writing the unit tests I found and fixed a crash in the promptfoo grading helper (inputs that are valid JSON but not chat messages).

## Technologies

Python 3.11, Anthropic Claude API (structured outputs), local ONNX embeddings (all-MiniLM-L6-v2) with NumPy cosine search, pytest, DeepEval, promptfoo, Langfuse, GitHub Actions, Mermaid for documentation.

## Results (measured, not projected)

- 76 offline unit/integration tests, all passing.
- Vector-mode retrieval over the 82 answerable questions: Hit@5 0.988, Recall@5 0.970, MRR 0.932, nDCG@5 0.935. One question fails, and is documented as a vocabulary-mismatch case.
- On a 10-question pilot, Claude query rewriting plus re-ranking reached Hit/Recall/MRR 1.0 versus 0.9/0.8/0.8 for plain vector search. This is a small pilot and I say so in the repo.

There are no clients, deployments or business metrics to report for this project.

## Skills it demonstrates

AI integration (LLM APIs, structured outputs, agents), QA for AI systems (golden datasets, metrics, LLM-as-judge, negative cases), test automation (pytest, mocking, fixtures, CI), failure-mode design and error handling, observability, technical documentation.

## How to describe it in a proposal

> "I recently built an open-source RAG evaluation harness to show how I test AI features: a golden set, ranking metrics, LLM-judge checks, offline mocked tests for failure paths, and CI. If your chatbot or document-search feature needs a way to catch regressions before users do, I can set up the same kind of safety net for it."

Keep it honest: describe it as an independently developed project.
