"""Thin wrapper around the Anthropic SDK, shared by the agents and the judges.

- Structured output via `messages.parse` (validated Pydantic objects).
- Server-side refusal fallbacks are on (`fallbacks="default"`): if the main model
  declines a request, the API retries it on a fallback model inside the same call.
- Every call is recorded as a Langfuse "generation" with token usage.
"""
from __future__ import annotations

import logging
from typing import Type, TypeVar

import anthropic
from pydantic import BaseModel

from .tracing import langfuse, observe

T = TypeVar("T", bound=BaseModel)
log = logging.getLogger(__name__)

FALLBACK_BETA = "server-side-fallback-2026-07-01"
MAX_TOKENS = 16000          # default ceiling for free-form answers and judge calls
STRUCTURED_MAX_TOKENS = 4000  # query planning / re-rank grades are short
REQUEST_TIMEOUT_S = 120.0
MAX_RETRIES = 4              # SDK retries 429/5xx/connection errors with exponential backoff

_client: anthropic.Anthropic | None = None


class LLMRefusal(RuntimeError):
    """The model declined the request (stop_reason == "refusal")."""


class LLMTruncated(RuntimeError):
    """The response hit max_tokens before finishing."""


def client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic(timeout=REQUEST_TIMEOUT_S, max_retries=MAX_RETRIES)
    return _client


def _record(response, model: str, effort: str, max_tokens: int) -> None:
    usage = response.usage
    langfuse().update_current_generation(
        model=getattr(response, "model", model),
        model_parameters={"effort": effort, "max_tokens": max_tokens},
        usage_details={
            "input": usage.input_tokens or 0,
            "output": usage.output_tokens or 0,
            "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", 0) or 0,
        },
    )


def _check(response) -> None:
    if response.stop_reason == "refusal":
        details = getattr(response, "stop_details", None)
        raise LLMRefusal(f"Model refused the request: {getattr(details, 'category', None)}")
    if response.stop_reason == "max_tokens":
        raise LLMTruncated("Response hit max_tokens before finishing")


@observe(name="llm.structured", as_type="generation")
def structured(*, model: str, system: str, user: str, schema: Type[T], effort: str = "low",
               max_tokens: int = STRUCTURED_MAX_TOKENS) -> T:
    """Ask Claude for output that matches a Pydantic schema."""
    response = client().beta.messages.parse(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_format=schema,
        output_config={"effort": effort},
        betas=[FALLBACK_BETA],
        fallbacks="default",
    )
    _check(response)
    _record(response, model, effort, max_tokens)
    parsed = response.parsed_output
    langfuse().update_current_generation(output=parsed.model_dump() if parsed else None)
    if parsed is None:
        raise RuntimeError("Model returned no parsable structured output")
    return parsed


@observe(name="llm.text", as_type="generation")
def text(*, model: str, system: str, user: str, effort: str = "medium", max_tokens: int = MAX_TOKENS) -> str:
    """Ask Claude for a plain-text answer."""
    response = client().beta.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": effort},
        betas=[FALLBACK_BETA],
        fallbacks="default",
    )
    _check(response)
    _record(response, model, effort, max_tokens)
    return "".join(b.text for b in response.content if b.type == "text").strip()
