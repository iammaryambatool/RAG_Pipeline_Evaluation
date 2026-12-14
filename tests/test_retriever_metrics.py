"""Deterministic retriever tests: Hit@k, Recall@k, Precision@k, MRR, nDCG.

    pytest tests/test_retriever_metrics.py                      # uses RETRIEVAL_MODE from .env
    $env:RETRIEVAL_MODE="vector"; pytest tests/test_retriever_metrics.py   # no API key needed

Per-question tests show which questions miss; the aggregate test enforces the
thresholds from .env. Scores are also attached to each trace in Langfuse.
"""
import os

import pytest

from conftest import ANSWERABLE
from evals.metrics import aggregate, score_all
from rag.tracing import score_trace

pytestmark = pytest.mark.retriever

THRESHOLDS = {
    "hit": float(os.getenv("MIN_HIT_RATE", "0.9")),
    "recall": float(os.getenv("MIN_RECALL", "0.8")),
    "precision": float(os.getenv("MIN_PRECISION", "0.3")),
    "mrr": float(os.getenv("MIN_MRR", "0.7")),
    "ndcg": float(os.getenv("MIN_NDCG", "0.7")),
}

_results: dict[str, dict] = {}


def _run(case, pipeline):
    if case.id not in _results:
        result = pipeline.retrieve(case.question, tags=["pytest", "retriever-metrics"])
        k = pipeline.settings.top_k
        scores = score_all(result.doc_ids, set(case.expected_docs), k)
        for name, value in scores.items():
            score_trace(result.trace_id, f"{name}@{k}" if name != "mrr" else "mrr", value)
        _results[case.id] = {"id": case.id, "question": case.question, "expected": case.expected_docs,
                             "retrieved": result.doc_ids, "chunks": [c.chunk_id for c in result.chunks],
                             "trace_id": result.trace_id, **scores}
    return _results[case.id]


@pytest.mark.parametrize("case", ANSWERABLE, ids=[c.id for c in ANSWERABLE])
def test_question_finds_a_relevant_doc(case, pipeline, report):
    row = _run(case, pipeline)
    report.setdefault("retriever_metrics", []).append(row)
    assert row["hit"] == 1.0, (
        f"No expected doc in top {pipeline.settings.top_k}.\n"
        f"  expected:  {row['expected']}\n  retrieved: {row['retrieved']}"
    )


def test_aggregate_thresholds(pipeline, report):
    rows = [_run(case, pipeline) for case in ANSWERABLE]
    summary = aggregate(rows)
    report["retriever_summary"] = {"settings": pipeline._settings_meta(), "scores": summary,
                                   "thresholds": THRESHOLDS}
    print("\nRetriever summary:", summary)
    failures = {m: (summary[m], t) for m, t in THRESHOLDS.items() if summary[m] < t}
    assert not failures, "Below threshold (score, min): " + ", ".join(f"{m}={v}" for m, v in failures.items())
