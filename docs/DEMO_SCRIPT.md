# Demo script and screenshot checklist

Nothing here is pre-recorded or simulated: you run each command yourself and capture what your machine shows.
Commands use PowerShell; on macOS/Linux use `export VAR=...` instead of `$env:VAR=...`.

## A. Screenshots to capture (save into `docs/images/`)

| # | File name | Command / action | What it proves | Cost |
|---|---|---|---|---|
| 1 | `tests-offline.png` | `python -m pytest tests/unit tests/integration` (terminal) | 76 offline tests pass in seconds, no key | free |
| 2 | `retriever-vector.png` | `$env:RETRIEVAL_MODE="vector"; python -m pytest tests/test_retriever_metrics.py` | retrieval scored against the golden set; shows the `va15` failure honestly | free |
| 3 | `promptfoo-grid.png` | `npm run pf:free` then `npm run pf:view`, screenshot the grid | questions x retriever setups comparison | free |
| 4 | `chat-show-chunks.png` | `python chat.py --show-chunks`, ask: *What do I pay to see a specialist or get an MRI at VA?* | queries, ranked chunks, answer with citations | ~3 Claude calls |
| 5 | `langfuse-trace.png` | open the trace link printed by `chat.py` | nested agent spans, token usage | same as #4 |
| 6 | `ci-green.png` | push the branch, open the Actions tab | CI badge is green | free |
| 7 (optional) | `agentic-vs-vector.png` | `python -m pytest tests/test_retriever_metrics.py` with `RETRIEVAL_MODE=agentic`, then compare to #2 | the full 82-question comparison | ~164+ Claude calls |

Do not edit the screenshots. Before capturing #4 and #5, check that no API keys are visible (the `.env` file must not be open, and Langfuse's key page must not be on screen).

Then add them to the README, for example under "Test results":

```markdown
![Offline tests](docs/images/tests-offline.png)
```

If you run #7, update the "Agentic vs vector: pilot only" paragraph in `README.md` and the Results section of `docs/UPWORK_CASE_STUDY.md` with your real numbers, and run `python scripts/make_test_report.py` again.

## B. Three-minute video outline

| Time | Show | Say (in your own words) |
|---|---|---|
| 0:00-0:25 | README top: overview image | The problem: teams change a RAG system with no way to know if it improved. This project is the testing harness for that. |
| 0:25-0:55 | `docs/architecture.md` sequence diagram | Three agents: rewrite the query, retrieve and re-rank, answer from the chunks only. |
| 0:55-1:30 | `chat.py --show-chunks` with the MRI question | Here is what was retrieved, with scores, and the cited answer. Here is the trace in Langfuse. |
| 1:30-2:10 | Offline pytest run, then open `tests/integration/test_integration_pipeline.py` | 76 tests with no API key. Here is a failure-recovery test: when the re-rank call fails, the pipeline falls back to vector order. |
| 2:10-2:40 | Retriever test run and `docs/TEST_REPORT.md` | Five ranking metrics against 82 golden questions. One question fails, and I kept it because it shows exactly what query rewriting is for. |
| 2:40-3:00 | promptfoo grid | Comparing setups side by side. Close: how this safety net could be applied to a client's chatbot. |

Record at 1080p, terminal font size 16+, no secrets on screen.

## C. Before/after comparison idea (honest version)

The "before" is plain vector search (`RETRIEVAL_MODE=vector`), the "after" is the agentic retriever. Show the same question (`va15`) in both modes with `chat.py --show-chunks --mode vector` versus `--mode agentic`. Only claim an improvement that you see on your screen, and say that it is one question unless you ran item 7 above.
