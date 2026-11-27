"""Deterministic retrieval metrics (no LLM involved).

All metrics work on document IDs in rank order, each document counted once
(several chunks of the same doc count as one hit, at the rank of its best chunk).

    retrieved = ["pricing", "refunds", "faq", "annual-plans", "contact"]
    relevant  = {"refunds", "annual-plans"}

    hit@5 = 1      recall@5 = 1.0    precision@5 = 0.4
    mrr   = 0.5    ndcg@5   = 0.65
"""
from __future__ import annotations

import math
from statistics import mean


def hit_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """1 if at least one relevant doc is in the top k, else 0."""
    return 1.0 if any(d in relevant for d in retrieved[:k]) else 0.0


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Share of the relevant docs that appear in the top k."""
    if not relevant:
        return 1.0
    return len(relevant.intersection(retrieved[:k])) / len(relevant)


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Share of the returned docs (top k) that are relevant."""
    top = retrieved[:k]
    if not top:
        return 0.0
    return sum(d in relevant for d in top) / len(top)


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    """1 / rank of the first relevant doc (0 if none). MRR is the mean of this."""
    for i, d in enumerate(retrieved, start=1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Binary-relevance nDCG: rewards relevant docs, more so near the top."""
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(retrieved[:k], start=1) if d in relevant)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def score_all(retrieved: list[str], relevant: set[str], k: int) -> dict[str, float]:
    return {
        "hit": hit_at_k(retrieved, relevant, k),
        "recall": recall_at_k(retrieved, relevant, k),
        "precision": precision_at_k(retrieved, relevant, k),
        "mrr": reciprocal_rank(retrieved, relevant),
        "ndcg": ndcg_at_k(retrieved, relevant, k),
    }


def aggregate(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = ["hit", "recall", "precision", "mrr", "ndcg"]
    return {key: round(mean(r[key] for r in rows), 4) for key in keys} if rows else {}
