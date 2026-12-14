"""Unit tests: settings validation, question validation, golden loader, helper scripts."""
import sys
from pathlib import Path

import pytest
import yaml

from evals.golden import load_golden
from rag.config import ConfigError, get_settings
from rag.pipeline import MAX_QUESTION_CHARS, InvalidQuestion, validate_question

pytestmark = pytest.mark.unit


# ---- settings -------------------------------------------------------------
def test_defaults_are_valid():
    s = get_settings()
    assert s.top_k >= 1 and s.retrieval_mode in ("vector", "agentic")


def test_overrides_are_applied_and_coerced():
    s = get_settings(top_k="3", chunk_size=400, chunk_overlap="50", retrieval_mode="vector")
    assert (s.top_k, s.chunk_size, s.chunk_overlap, s.retrieval_mode) == (3, 400, 50, "vector")


def test_none_overrides_are_ignored():
    assert get_settings(top_k=None).top_k == get_settings().top_k


@pytest.mark.parametrize("overrides", [
    {"retrieval_mode": "agentc"},          # typo
    {"top_k": 0}, {"top_k": -1},
    {"top_k": "five"},
    {"chunk_size": 10},
    {"chunk_size": 200, "chunk_overlap": 200},
    {"chunk_size": 200, "chunk_overlap": -1},
])
def test_invalid_settings_raise_config_error(overrides):
    with pytest.raises(ConfigError):
        get_settings(**overrides)


# ---- question validation --------------------------------------------------
def test_question_is_trimmed():
    assert validate_question("  hello?  ") == "hello?"


@pytest.mark.parametrize("bad", ["", "   ", "\n\t", None, 42])
def test_empty_or_non_string_question_rejected(bad):
    with pytest.raises(InvalidQuestion):
        validate_question(bad)


def test_overlong_question_rejected_and_boundary_accepted():
    assert validate_question("x" * MAX_QUESTION_CHARS)
    with pytest.raises(InvalidQuestion):
        validate_question("x" * (MAX_QUESTION_CHARS + 1))


# ---- golden loader --------------------------------------------------------
def _write_golden(path: Path, items: list[dict]) -> Path:
    path.write_text(yaml.safe_dump(items), encoding="utf-8")
    return path


def test_real_golden_set_is_consistent():
    cases = load_golden()
    ids = [c.id for c in cases]
    assert len(ids) == len(set(ids)), "duplicate golden ids"
    assert any(not c.expected_docs for c in cases), "golden set should contain unanswerable questions"
    assert all(c.question.strip() and c.expected_answer.strip() for c in cases)


def test_loader_rejects_unknown_expected_doc(tmp_path):
    f = _write_golden(tmp_path / "g.yaml", [{"id": "x1", "question": "q", "expected_docs": ["no-such-doc"], "expected_answer": "a"}])
    with pytest.raises(ValueError, match="not found"):
        load_golden(f)


def test_loader_rejects_unknown_ids_filter():
    with pytest.raises(ValueError, match="not in golden set"):
        load_golden(ids=["does-not-exist"])


def test_loader_rejects_missing_required_field(tmp_path):
    f = _write_golden(tmp_path / "g.yaml", [{"id": "x1", "question": "q"}])
    with pytest.raises(TypeError):
        load_golden(f)


def test_loader_empty_file_returns_no_cases(tmp_path):
    f = tmp_path / "g.yaml"
    f.write_text("", encoding="utf-8")
    assert load_golden(f) == []


# ---- helper scripts -------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]


def test_doc_id_for_url():
    sys.path.insert(0, str(ROOT / "scripts"))
    from fetch_urls import doc_id_for

    assert doc_id_for("https://www.Example.com/help/Refund-Policy?x=1") == "example-com-help-refund-policy"
    assert doc_id_for("https://example.com/") == "example-com"
    assert len(doc_id_for("https://example.com/" + "a" * 300)) <= 80


def test_grader_splits_chat_messages_and_plain_text():
    sys.path.insert(0, str(ROOT / "promptfoo"))
    from grader import DEFAULT_SYSTEM, _split

    system, user = _split('[{"role":"system","content":"S"},{"role":"user","content":"U"}]')
    assert (system, user) == ("S", "U")
    assert _split("plain prompt") == (DEFAULT_SYSTEM, "plain prompt")
    assert _split("[1, 2]") == (DEFAULT_SYSTEM, "[1, 2]")  # valid JSON but not chat messages
