"""Orchestrates the three agents. Code decides the order (a fixed workflow),
which keeps the retriever step isolated and testable on its own."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .agents import AnswerAgent, QueryAgent, RetrievedChunk, RetrieverAgent
from .config import Settings, get_settings
from .tracing import langfuse, observe, propagate_attributes

log = logging.getLogger(__name__)
MAX_QUESTION_CHARS = 2000


class InvalidQuestion(ValueError):
    """The question is empty or too long."""


def validate_question(question: str) -> str:
    if not isinstance(question, str) or not question.strip():
        raise InvalidQuestion("Question must be a non-empty string")
    question = question.strip()
    if len(question) > MAX_QUESTION_CHARS:
        raise InvalidQuestion(f"Question is too long ({len(question)} chars, max {MAX_QUESTION_CHARS})")
    return question


@dataclass
class RAGResult:
    question: str
    queries: list[str]
    chunks: list[RetrievedChunk]
    answer: str | None = None
    trace_id: str | None = None
    settings: dict = field(default_factory=dict)

    @property
    def doc_ids(self) -> list[str]:
        """Retrieved doc IDs in rank order, each listed once."""
        seen: list[str] = []
        for c in self.chunks:
            if c.doc_id not in seen:
                seen.append(c.doc_id)
        return seen

    def to_dict(self) -> dict:
        return {"question": self.question, "queries": self.queries, "answer": self.answer,
                "doc_ids": self.doc_ids, "chunks": [c.to_dict() for c in self.chunks],
                "trace_id": self.trace_id, "settings": self.settings}


class RAGPipeline:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.query_agent = QueryAgent(self.settings)
        self.retriever_agent = RetrieverAgent(self.settings)
        self.answer_agent = AnswerAgent(self.settings)

    def _settings_meta(self) -> dict:
        s = self.settings
        return {"top_k": str(s.top_k), "chunk_size": str(s.chunk_size), "chunk_overlap": str(s.chunk_overlap),
                "mode": s.retrieval_mode, "model": s.agent_model}

    @observe(name="rag_retrieve", as_type="chain")
    def _retrieve(self, question: str) -> RAGResult:
        queries = self.query_agent.run(question)
        chunks = self.retriever_agent.run(question, queries)
        return RAGResult(question, queries, chunks, trace_id=langfuse().get_current_trace_id(),
                         settings=self._settings_meta())

    @observe(name="rag_pipeline", as_type="chain")
    def _ask(self, question: str) -> RAGResult:
        result = self._retrieve(question)
        result.answer = self.answer_agent.run(question, result.chunks)
        result.trace_id = langfuse().get_current_trace_id()
        langfuse().update_current_span(output={"answer": result.answer, "doc_ids": result.doc_ids})
        return result

    def retrieve(self, question: str, tags: list[str] | None = None, session_id: str | None = None) -> RAGResult:
        """Run only the query agent and retriever agent (for retriever tests)."""
        question = validate_question(question)
        with propagate_attributes(trace_name="rag-retrieve", tags=tags or [], session_id=session_id,
                                  metadata=self._settings_meta()):
            return self._retrieve(question)

    def ask(self, question: str, tags: list[str] | None = None, session_id: str | None = None) -> RAGResult:
        """Run all three agents and return the answer plus what was retrieved."""
        question = validate_question(question)
        with propagate_attributes(trace_name="rag-ask", tags=tags or [], session_id=session_id,
                                  metadata=self._settings_meta()):
            return self._ask(question)
