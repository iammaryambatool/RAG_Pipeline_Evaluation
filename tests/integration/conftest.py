"""Shared fixtures for the offline integration tests: a tiny corpus, a deterministic fake
embedder (no model download) and a scripted fake LLM (no API key, no network)."""
import re
import zlib

import numpy as np
import pytest

from rag import llm, store
from rag.config import get_settings

DOCS = {
    "refund-policy": "# Refund policy\n\n## Annual plans\n\nAnnual plans can be fully refunded within 30 days of purchase.\n\n"
                     "## Monthly plans\n\nMonthly plans are not refundable after the billing date.",
    "shipping": "# Shipping\n\nOrders ship within two business days. Express shipping arrives overnight for a fee.",
    "security": "# Security\n\nAll data is encrypted at rest and in transit. Two-factor authentication is available.",
}


def fake_embed(texts: list[str]) -> np.ndarray:
    """Hashed bag-of-words: texts sharing words get similar vectors. Deterministic."""
    out = np.zeros((len(texts), 256), dtype=np.float32)
    for row, text in enumerate(texts):
        for word in re.findall(r"[a-z]+", text.lower()):
            out[row, zlib.crc32(word.encode()) % 256] += 1.0
    return out / np.clip(np.linalg.norm(out, axis=1, keepdims=True), 1e-12, None)


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    for doc_id, body in DOCS.items():
        (docs / f"{doc_id}.md").write_text(body, encoding="utf-8")
    monkeypatch.setattr(store, "DOCS_DIR", docs)
    monkeypatch.setattr(store, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(store, "embed", fake_embed)
    monkeypatch.setattr(store, "_indexes", {})
    return docs


class FakeLLM:
    """Scripted stand-in for rag.llm. Each handler may be a value or an exception to raise."""

    def __init__(self):
        self.plan = ["annual plan refund"]
        self.grade = None  # callable(hits_count) -> list[(candidate, relevance)] or Exception
        self.answer = "Annual plans can be refunded within 30 days [refund-policy]."
        self.calls = []

    def structured(self, *, model, system, user, schema, **kw):
        self.calls.append(schema.__name__)
        if schema.__name__ == "SearchPlan":
            if isinstance(self.plan, Exception):
                raise self.plan
            return schema(search_queries=self.plan)
        count = user.count("<candidate ")
        result = self.grade(count) if self.grade else [(i, 3 - min(i, 3)) for i in range(count)]
        if isinstance(result, Exception):
            raise result
        return schema(grades=[{"candidate": c, "relevance": r} for c, r in result])

    def text(self, *, model, system, user, **kw):
        self.calls.append("text")
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.fixture
def fake_llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(llm, "structured", fake.structured)
    monkeypatch.setattr(llm, "text", fake.text)
    return fake


@pytest.fixture
def agentic():
    return get_settings(retrieval_mode="agentic", top_k=3)


@pytest.fixture
def vector():
    return get_settings(retrieval_mode="vector", top_k=3)
