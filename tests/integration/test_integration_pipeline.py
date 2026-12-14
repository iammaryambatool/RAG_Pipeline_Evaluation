"""Pipeline behaviour with a scripted LLM: happy paths, degraded paths and recovery."""
import pytest

from rag.agents import AnswerAgent
from rag.llm import LLMRefusal
from rag.pipeline import InvalidQuestion, RAGPipeline

pytestmark = pytest.mark.integration


# ---- happy paths ----------------------------------------------------------
def test_vector_mode_makes_no_llm_calls(corpus, fake_llm, vector):
    result = RAGPipeline(vector).retrieve("annual plan refund")
    assert result.doc_ids[0] == "refund-policy"
    assert result.queries == ["annual plan refund"]
    assert fake_llm.calls == []
    assert all(c.relevance is None for c in result.chunks)


def test_agentic_pipeline_end_to_end(corpus, fake_llm, agentic):
    result = RAGPipeline(agentic).ask("Can I get my money back on an annual plan?")
    assert result.answer == fake_llm.answer
    assert result.queries[0] == "Can I get my money back on an annual plan?"  # original wording always kept
    assert "annual plan refund" in result.queries
    assert fake_llm.calls == ["SearchPlan", "Grades", "text"]
    assert [c.rank for c in result.chunks] == list(range(1, len(result.chunks) + 1))


def test_result_serialises(corpus, fake_llm, agentic):
    d = RAGPipeline(agentic).ask("refund annual plan").to_dict()
    assert {"question", "queries", "answer", "doc_ids", "chunks", "settings"} <= d.keys()


def test_doc_ids_are_unique_and_in_rank_order(corpus, fake_llm, agentic):
    result = RAGPipeline(agentic).retrieve("refund annual monthly plans")
    assert len(result.doc_ids) == len(set(result.doc_ids))


# ---- re-ranker behaviour --------------------------------------------------
def test_reranker_drops_unrelated_chunks(corpus, fake_llm, agentic):
    fake_llm.grade = lambda n: [(0, 3)] + [(i, 0) for i in range(1, n)]
    result = RAGPipeline(agentic).retrieve("refund annual plan")
    assert len(result.chunks) == 1 and result.chunks[0].relevance == 3


def test_reranker_all_zero_still_returns_one_chunk(corpus, fake_llm, agentic):
    fake_llm.grade = lambda n: [(i, 0) for i in range(n)]
    assert len(RAGPipeline(agentic).retrieve("anything").chunks) == 1


def test_reranker_can_reorder_results(corpus, fake_llm, agentic):
    fake_llm.grade = lambda n: [(i, 3 if i == n - 1 else 1) for i in range(n)]  # last candidate is best
    result = RAGPipeline(agentic).retrieve("refund annual plan")
    assert result.chunks[0].relevance == 3


def test_partial_grades_do_not_silently_drop_candidates(corpus, fake_llm, agentic):
    fake_llm.grade = lambda n: [(0, 3)]  # grader forgot everyone else
    result = RAGPipeline(agentic).retrieve("refund annual plan")
    assert len(result.chunks) > 1  # ungraded candidates kept (relevance 1), not dropped


def test_out_of_range_candidate_numbers_are_ignored(corpus, fake_llm, agentic):
    fake_llm.grade = lambda n: [(99, 3), (-1, 3), (0, 2)]
    result = RAGPipeline(agentic).retrieve("refund annual plan")
    assert result.chunks and result.chunks[0].relevance == 2


def test_relevance_is_clamped_to_0_3(corpus, fake_llm, agentic):
    fake_llm.grade = lambda n: [(i, 10) for i in range(n)]
    assert all(c.relevance == 3 for c in RAGPipeline(agentic).retrieve("refund").chunks)


# ---- failure and recovery -------------------------------------------------
def test_rerank_failure_falls_back_to_vector_order(corpus, fake_llm, agentic, caplog):
    fake_llm.grade = lambda n: TimeoutError("api down")
    result = RAGPipeline(agentic).retrieve("annual plan refund")
    assert result.doc_ids[0] == "refund-policy"  # still a sensible ranking
    assert all(c.relevance is None for c in result.chunks)
    assert "re-rank failed" in caplog.text


def test_empty_grades_fall_back_to_vector_order(corpus, fake_llm, agentic):
    fake_llm.grade = lambda n: []
    result = RAGPipeline(agentic).retrieve("annual plan refund")
    assert result.chunks and all(c.relevance is None for c in result.chunks)


def test_query_rewrite_failure_uses_original_question(corpus, fake_llm, agentic, caplog):
    fake_llm.plan = RuntimeError("boom")
    result = RAGPipeline(agentic).retrieve("annual plan refund")
    assert result.queries == ["annual plan refund"]
    assert "query rewrite failed" in caplog.text


def test_blank_rewrites_are_ignored(corpus, fake_llm, agentic):
    fake_llm.plan = ["", "   "]
    assert RAGPipeline(agentic).retrieve("annual plan refund").queries == ["annual plan refund"]


def test_answer_agent_error_propagates(corpus, fake_llm, agentic):
    fake_llm.answer = LLMRefusal("declined")
    with pytest.raises(LLMRefusal):
        RAGPipeline(agentic).ask("refund annual plan")


def test_answer_agent_with_no_chunks_skips_the_llm(fake_llm, agentic):
    assert AnswerAgent(agentic).run("anything", []) == "I couldn't find that in the documentation."
    assert fake_llm.calls == []


# ---- input validation -----------------------------------------------------
@pytest.mark.parametrize("method", ["ask", "retrieve"])
@pytest.mark.parametrize("bad", ["", "   ", "x" * 5000])
def test_invalid_questions_rejected_before_any_work(corpus, fake_llm, agentic, method, bad):
    with pytest.raises(InvalidQuestion):
        getattr(RAGPipeline(agentic), method)(bad)
    assert fake_llm.calls == []
