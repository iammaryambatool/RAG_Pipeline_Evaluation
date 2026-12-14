"""Langfuse setup. If no Langfuse keys are configured, tracing is switched off
and the pipeline still works (useful for offline retriever tests)."""
from __future__ import annotations

import os

from langfuse import Langfuse, get_client, observe, propagate_attributes  # noqa: F401  (re-exported)

from . import config  # noqa: F401  (loads .env before Langfuse reads env vars)

# RAG_DISABLE_TRACING=1 forces tracing off (used by the offline unit/integration tests and CI).
TRACING_ENABLED = (bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))
                   and os.getenv("RAG_DISABLE_TRACING", "").lower() not in ("1", "true", "yes"))

# Initialise the singleton client once; get_client() returns it everywhere else.
_client = Langfuse(tracing_enabled=TRACING_ENABLED)


def langfuse() -> Langfuse:
    return get_client()


def score_trace(trace_id: str | None, name: str, value: float, comment: str | None = None) -> None:
    """Attach an evaluation score to a pipeline trace in Langfuse."""
    if not (TRACING_ENABLED and trace_id):
        return
    langfuse().create_score(trace_id=trace_id, name=name, value=float(value), data_type="NUMERIC", comment=comment)


def flush() -> None:
    if TRACING_ENABLED:
        langfuse().flush()
