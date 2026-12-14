"""The three agents of the pipeline.

1. QueryAgent     - turns the user's question into 1-3 focused search queries.
2. RetrieverAgent - runs vector search for each query, merges the candidates and
                    (in agentic mode) asks Claude to grade and re-rank them.
3. AnswerAgent    - answers only from the retrieved chunks and cites doc IDs.

Each agent is a Langfuse "agent" observation, so a trace shows exactly what
every step received and returned.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

from pydantic import BaseModel, Field

from . import llm
from .config import Settings
from .store import vector_search
from .tracing import langfuse, observe

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- 1. Query agent
class SearchPlan(BaseModel):
    search_queries: list[str] = Field(description="1 to 3 short search queries, most important first")


QUERY_SYSTEM = """You prepare search queries for a document retrieval system.
Rewrite the user's question into 1-3 short, specific search queries that would match the wording of internal documentation.
If the question has several parts, give each part its own query. Keep names, numbers and product terms exactly as written.
Do not answer the question."""


class QueryAgent:
    def __init__(self, settings: Settings):
        self.settings = settings

    @observe(name="query_agent", as_type="agent")
    def run(self, question: str) -> list[str]:
        if self.settings.retrieval_mode == "vector":
            return [question]
        try:
            plan = llm.structured(model=self.settings.agent_model, system=QUERY_SYSTEM, user=question,
                                  schema=SearchPlan, effort="low")
        except Exception as exc:  # degrade to plain search on the original question instead of failing the request
            log.warning("query rewrite failed (%s: %s); using the original question", type(exc).__name__, exc)
            return [question]
        queries = [q.strip() for q in plan.search_queries if q.strip()][:3]
        # Always keep the original wording too: rewrites can drop exact terms.
        return [question] + [q for q in queries if q.lower() != question.lower()]


# ------------------------------------------------------------ 2. Retriever agent
@dataclass
class RetrievedChunk:
    rank: int
    chunk_id: str
    doc_id: str
    title: str
    text: str
    similarity: float
    relevance: int | None = None  # 0-3 from the re-ranker, None in vector mode

    def to_dict(self) -> dict:
        return asdict(self)


class ChunkGrade(BaseModel):
    candidate: int = Field(description="Candidate number as shown in the list")
    relevance: int = Field(description="0 = unrelated, 1 = same topic but does not help, 2 = partly answers, 3 = directly answers")


class Grades(BaseModel):
    grades: list[ChunkGrade]


RERANK_SYSTEM = """You grade search results for a retrieval system.
For every candidate, judge how useful it is for answering the question, using only the candidate's own text.
Grade every candidate exactly once."""


class RetrieverAgent:
    def __init__(self, settings: Settings):
        self.settings = settings

    @observe(name="vector_search", as_type="retriever")
    def _search(self, queries: list[str]) -> list[dict]:
        """Search every query, keep each chunk once with its best similarity."""
        per_query = max(self.settings.top_k * 2, 8) if self.settings.retrieval_mode == "agentic" else self.settings.top_k
        best: dict[str, dict] = {}
        for q in queries:
            for hit in vector_search(self.settings, q, per_query):
                if hit["chunk_id"] not in best or hit["similarity"] > best[hit["chunk_id"]]["similarity"]:
                    best[hit["chunk_id"]] = hit
        hits = sorted(best.values(), key=lambda h: h["similarity"], reverse=True)
        langfuse().update_current_span(
            input={"queries": queries, "per_query": per_query},
            output=[{"chunk_id": h["chunk_id"], "similarity": h["similarity"]} for h in hits],
        )
        return hits

    @observe(name="rerank", as_type="evaluator")
    def _rerank(self, question: str, hits: list[dict]) -> list[tuple[dict, int]] | None:
        """Grade candidates with Claude. Returns None when grading is unavailable (caller falls back)."""
        listing = "\n\n".join(f"<candidate n=\"{i}\" doc=\"{h['doc_id']}\">\n{h['text']}\n</candidate>"
                              for i, h in enumerate(hits))
        try:
            grades = llm.structured(model=self.settings.agent_model, system=RERANK_SYSTEM,
                                    user=f"Question: {question}\n\nCandidates:\n{listing}", schema=Grades, effort="low")
        except Exception as exc:  # keep vector order rather than failing the whole request
            log.warning("re-rank failed (%s: %s); falling back to vector order", type(exc).__name__, exc)
            return None
        score = {g.candidate: max(0, min(3, g.relevance)) for g in grades.grades if 0 <= g.candidate < len(hits)}
        if not score:
            log.warning("re-rank returned no usable grades; falling back to vector order")
            return None
        # Candidates the grader skipped are kept at relevance 1 ("same topic") rather than silently dropped.
        ranked = [(h, score.get(i, 1)) for i, h in enumerate(hits)]
        # Sort by relevance grade, then by vector similarity as the tie-breaker.
        ranked.sort(key=lambda pair: (pair[1], pair[0]["similarity"]), reverse=True)
        return ranked

    @observe(name="retriever_agent", as_type="agent")
    def run(self, question: str, queries: list[str]) -> list[RetrievedChunk]:
        hits = self._search(queries)
        if self.settings.retrieval_mode == "agentic" and hits:
            ranked = self._rerank(question, hits)
            if ranked is None:
                kept = [(h, None) for h in hits]
            else:
                # Drop chunks the grader marked unrelated, but never return nothing.
                kept = [p for p in ranked if p[1] > 0] or ranked[:1]
        else:
            kept = [(h, None) for h in hits]
        kept = kept[: self.settings.top_k]
        chunks = [RetrievedChunk(rank=i + 1, relevance=rel, **{k: h[k] for k in
                  ("chunk_id", "doc_id", "title", "text", "similarity")}) for i, (h, rel) in enumerate(kept)]
        langfuse().update_current_span(
            output=[{"rank": c.rank, "chunk_id": c.chunk_id, "relevance": c.relevance} for c in chunks],
            metadata={"top_k": self.settings.top_k, "mode": self.settings.retrieval_mode,
                      "retrieved_doc_ids": [c.doc_id for c in chunks]},
        )
        return chunks


# --------------------------------------------------------------- 3. Answer agent
ANSWER_SYSTEM = """You answer questions using only the documentation excerpts provided.
- Base every statement on the excerpts. Do not use outside knowledge.
- Cite the source after each fact as [doc_id].
- If the excerpts do not contain the answer, say "I couldn't find that in the documentation." and stop.
- Be concise."""


class AnswerAgent:
    def __init__(self, settings: Settings):
        self.settings = settings

    @observe(name="answer_agent", as_type="agent")
    def run(self, question: str, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return "I couldn't find that in the documentation."
        context = "\n\n".join(f"<excerpt doc_id=\"{c.doc_id}\">\n{c.text}\n</excerpt>" for c in chunks)
        return llm.text(model=self.settings.agent_model, system=ANSWER_SYSTEM,
                        user=f"{context}\n\nQuestion: {question}", effort="medium")
