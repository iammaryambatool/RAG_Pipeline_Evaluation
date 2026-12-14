"""Unit tests for evals/metrics.py (pure functions, no I/O, no API)."""
import math

import pytest

from evals.metrics import aggregate, hit_at_k, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank, score_all

pytestmark = pytest.mark.unit

# Worked example from the module docstring.
RETRIEVED = ["pricing", "refunds", "faq", "annual-plans", "contact"]
RELEVANT = {"refunds", "annual-plans"}


def test_docstring_example_scores():
    s = score_all(RETRIEVED, RELEVANT, 5)
    assert s["hit"] == 1.0
    assert s["recall"] == 1.0
    assert s["precision"] == pytest.approx(0.4)
    assert s["mrr"] == pytest.approx(0.5)
    expected_dcg = 1 / math.log2(3) + 1 / math.log2(5)
    expected_idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert s["ndcg"] == pytest.approx(expected_dcg / expected_idcg)


def test_perfect_ranking_scores_one():
    s = score_all(["a", "b", "x"], {"a", "b"}, 3)
    assert s["ndcg"] == pytest.approx(1.0)
    assert s["mrr"] == 1.0 and s["recall"] == 1.0


def test_nothing_relevant_retrieved_scores_zero():
    s = score_all(["x", "y"], {"a"}, 2)
    assert s == {"hit": 0.0, "recall": 0.0, "precision": 0.0, "mrr": 0.0, "ndcg": 0.0}


def test_k_cuts_off_the_ranking():
    assert hit_at_k(["x", "a"], {"a"}, 1) == 0.0
    assert hit_at_k(["x", "a"], {"a"}, 2) == 1.0
    assert recall_at_k(["a", "x", "b"], {"a", "b"}, 2) == 0.5


def test_mrr_uses_first_relevant_rank():
    assert reciprocal_rank(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)


def test_empty_retrieval_does_not_crash():
    assert precision_at_k([], {"a"}, 5) == 0.0
    assert reciprocal_rank([], {"a"}) == 0.0
    assert ndcg_at_k([], {"a"}, 5) == 0.0


def test_empty_relevant_set_edge_case():
    # Documented behaviour: no expected docs -> recall is vacuously 1, nDCG is 0.
    # (Unanswerable golden cases are therefore excluded from retrieval metrics by the test suite.)
    assert recall_at_k(["a"], set(), 3) == 1.0
    assert ndcg_at_k(["a"], set(), 3) == 0.0


def test_k_zero_is_safe():
    assert precision_at_k(["a"], {"a"}, 0) == 0.0
    assert hit_at_k(["a"], {"a"}, 0) == 0.0


def test_aggregate_means_and_empty_input():
    rows = [score_all(["a"], {"a"}, 1), score_all(["x"], {"a"}, 1)]
    assert aggregate(rows)["hit"] == 0.5
    assert aggregate([]) == {}
