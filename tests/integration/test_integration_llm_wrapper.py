"""rag/llm.py against a fake Anthropic client: refusal, truncation, client configuration."""
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from rag import llm

pytestmark = pytest.mark.integration


class Out(BaseModel):
    value: int


def _response(stop_reason="end_turn", parsed=None, text="hello"):
    return SimpleNamespace(
        stop_reason=stop_reason, stop_details=SimpleNamespace(category="policy"), model="fake-model",
        usage=SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=0),
        parsed_output=parsed, content=[SimpleNamespace(type="text", text=text)])


def _fake_client(response, seen):
    def create(**kw):
        seen.update(kw)
        return response
    return SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(parse=create, create=create)))


def test_structured_returns_parsed_output_and_uses_small_token_budget(monkeypatch):
    seen = {}
    monkeypatch.setattr(llm, "client", lambda: _fake_client(_response(parsed=Out(value=7)), seen))
    assert llm.structured(model="m", system="s", user="u", schema=Out) == Out(value=7)
    assert seen["max_tokens"] == llm.STRUCTURED_MAX_TOKENS < llm.MAX_TOKENS
    assert seen["fallbacks"] == "default"


def test_text_joins_text_blocks(monkeypatch):
    monkeypatch.setattr(llm, "client", lambda: _fake_client(_response(text="  hi there "), {}))
    assert llm.text(model="m", system="s", user="u") == "hi there"


def test_refusal_raises_llm_refusal(monkeypatch):
    monkeypatch.setattr(llm, "client", lambda: _fake_client(_response(stop_reason="refusal"), {}))
    with pytest.raises(llm.LLMRefusal, match="policy"):
        llm.text(model="m", system="s", user="u")


def test_truncation_raises_llm_truncated(monkeypatch):
    monkeypatch.setattr(llm, "client", lambda: _fake_client(_response(stop_reason="max_tokens"), {}))
    with pytest.raises(llm.LLMTruncated):
        llm.structured(model="m", system="s", user="u", schema=Out)


def test_unparsable_structured_output_raises(monkeypatch):
    monkeypatch.setattr(llm, "client", lambda: _fake_client(_response(parsed=None), {}))
    with pytest.raises(RuntimeError, match="no parsable"):
        llm.structured(model="m", system="s", user="u", schema=Out)


def test_real_client_is_configured_with_timeout_and_retries(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setattr(llm, "_client", None)
    c = llm.client()
    assert c.max_retries == llm.MAX_RETRIES and c.timeout == llm.REQUEST_TIMEOUT_S
    monkeypatch.setattr(llm, "_client", None)
