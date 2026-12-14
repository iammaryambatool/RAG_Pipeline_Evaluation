"""LLM-as-judge tests with DeepEval (Claude is the judge).

Retriever metrics (judge reads the retrieved chunks):
  - ContextualPrecision : are the relevant chunks ranked above irrelevant ones?
  - ContextualRecall    : do the chunks contain everything the expected answer needs?
  - ContextualRelevancy : how much of the retrieved text is relevant to the question?
Answer metrics:
  - Faithfulness        : is the answer supported by the chunks (no made-up facts)?
  - AnswerRelevancy     : does the answer address the question?

    pytest tests/test_rag_judge.py -m judge

Each test costs several Claude calls, so these are marked `judge` and kept
separate from the fast deterministic tests.
"""
import os

import pytest
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.test_case import LLMTestCase

from conftest import ANSWERABLE
from evals.judge import ClaudeJudge
from rag.tracing import score_trace

pytestmark = [pytest.mark.judge, pytest.mark.live]

THRESHOLD = float(os.getenv("JUDGE_THRESHOLD", "0.7"))


@pytest.fixture(scope="module")
def judge():
    if not os.getenv("ANTHROPIC_API_KEY"):
        pytest.skip("LLM-as-judge tests need ANTHROPIC_API_KEY")
    return ClaudeJudge()


def _metrics(judge):
    common = dict(threshold=THRESHOLD, model=judge, include_reason=True, async_mode=False)
    return [
        ContextualPrecisionMetric(**common),
        ContextualRecallMetric(**common),
        ContextualRelevancyMetric(**common),
        FaithfulnessMetric(**common),
        AnswerRelevancyMetric(**common),
    ]


@pytest.mark.parametrize("case", ANSWERABLE, ids=[c.id for c in ANSWERABLE])
def test_rag_quality(case, pipeline, judge, report):
    result = pipeline.ask(case.question, tags=["pytest", "deepeval"])
    test_case = LLMTestCase(
        input=case.question,
        actual_output=result.answer,
        expected_output=case.expected_answer,
        retrieval_context=[c.text for c in result.chunks],
    )

    row = {"id": case.id, "question": case.question, "answer": result.answer,
           "retrieved": result.doc_ids, "trace_id": result.trace_id, "metrics": {}}
    failed = []
    for metric in _metrics(judge):
        metric.measure(test_case)
        name = metric.__class__.__name__.removesuffix("Metric")
        row["metrics"][name] = {"score": metric.score, "passed": metric.is_successful(), "reason": metric.reason}
        score_trace(result.trace_id, f"deepeval.{name}", metric.score, comment=metric.reason)
        if not metric.is_successful():
            failed.append(f"{name}={metric.score:.2f}: {metric.reason}")
    report.setdefault("deepeval_results", []).append(row)

    assert not failed, f"Q: {case.question}\nA: {result.answer}\n\n" + "\n".join(failed)
