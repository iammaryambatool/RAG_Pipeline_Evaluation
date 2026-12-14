"""Live check (calls Claude): for questions whose answer is NOT in the corpus, the pipeline
must admit it instead of inventing an answer.

    pytest -m live tests/test_unanswerable_live.py

Costs about 3 Claude calls per unanswerable question (6 questions in the golden set).
"""
import os

import pytest

from conftest import UNANSWERABLE

pytestmark = pytest.mark.live

REFUSAL_PHRASE = "couldn't find that in the documentation"


@pytest.mark.parametrize("case", UNANSWERABLE, ids=[c.id for c in UNANSWERABLE])
def test_unanswerable_question_is_declined(case, pipeline):
    if not os.getenv("ANTHROPIC_API_KEY"):
        pytest.skip("needs ANTHROPIC_API_KEY")
    result = pipeline.ask(case.question, tags=["pytest", "unanswerable"])
    assert REFUSAL_PHRASE in result.answer.lower().replace("’", "'"), (
        f"Expected a 'not found' answer, got: {result.answer}")
