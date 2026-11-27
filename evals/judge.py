"""Claude as the LLM judge for DeepEval.

DeepEval's metrics call `generate(prompt, schema=SomePydanticModel)` and expect
an instance of that schema back. We use Claude's structured outputs for this,
with a plain-JSON fallback if a schema can't be used as a structured output.
"""
from __future__ import annotations

import asyncio
import json

import anthropic
from deepeval.models import DeepEvalBaseLLM

from rag import llm
from rag.config import get_settings

JUDGE_SYSTEM = "You are a strict, careful evaluator. Follow the evaluation instructions exactly."


class ClaudeJudge(DeepEvalBaseLLM):
    def __init__(self, model: str | None = None):
        self.model_id = model or get_settings().judge_model
        super().__init__(self.model_id)

    def load_model(self):
        return llm.client()

    def get_model_name(self) -> str:
        return self.model_id

    def supports_temperature(self):
        return False

    def generate(self, prompt: str, schema=None, **kwargs):
        if schema is None:
            return llm.text(model=self.model_id, system=JUDGE_SYSTEM, user=prompt, effort="medium")
        try:
            return llm.structured(model=self.model_id, system=JUDGE_SYSTEM, user=prompt, schema=schema, effort="medium")
        except anthropic.BadRequestError:
            # Schema not accepted as a structured output: ask for JSON and validate locally.
            raw = llm.text(model=self.model_id, system=JUDGE_SYSTEM, effort="medium",
                           user=f"{prompt}\n\nReturn only JSON matching this schema:\n"
                                f"{json.dumps(schema.model_json_schema())}")
            raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
            return schema.model_validate_json(raw)

    async def a_generate(self, prompt: str, schema=None, **kwargs):
        return await asyncio.to_thread(self.generate, prompt, schema)
