"""promptfoo grading provider: Claude as the LLM judge.

promptfoo's model-graded assertions (context-relevance, context-recall,
context-faithfulness, llm-rubric, factuality) send their grading prompt here.
The prompt is either plain text or a JSON list of chat messages.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEFAULT_SYSTEM = "You are a strict, careful evaluator. Follow the grading instructions and output format exactly."


def _split(prompt: str) -> tuple[str, str]:
    try:
        messages = json.loads(prompt)
    except (json.JSONDecodeError, TypeError):
        return DEFAULT_SYSTEM, prompt
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        return DEFAULT_SYSTEM, prompt  # plain text that merely happens to parse as JSON
    system = "\n\n".join(m.get("content", "") for m in messages if m.get("role") == "system") or DEFAULT_SYSTEM
    user = "\n\n".join(m.get("content", "") for m in messages if m.get("role") != "system")
    return system, user


def call_api(prompt, options, context):
    # Imported here so the worker starts within promptfoo's 30 s limit (see provider.py).
    from rag import llm
    from rag.config import get_settings

    system, user = _split(prompt)
    model = ((options or {}).get("config") or {}).get("model") or get_settings().judge_model
    try:
        return {"output": llm.text(model=model, system=system, user=user, effort="medium")}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
