import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.config import REPORTS_DIR, get_settings  # noqa: E402  (also loads .env)
from rag.pipeline import RAGPipeline  # noqa: E402
from rag.tracing import flush  # noqa: E402
from evals.golden import load_golden  # noqa: E402

GOLDEN = load_golden()
ANSWERABLE = [c for c in GOLDEN if c.expected_docs]      # retrieval metrics apply
UNANSWERABLE = [c for c in GOLDEN if not c.expected_docs]  # answer must admit it has no answer


def needs_api_key(settings) -> bool:
    return settings.retrieval_mode == "agentic"


@pytest.fixture(scope="session")
def settings():
    s = get_settings()
    if needs_api_key(s) and not os.getenv("ANTHROPIC_API_KEY"):
        pytest.skip("RETRIEVAL_MODE=agentic needs ANTHROPIC_API_KEY (or run with RETRIEVAL_MODE=vector)")
    return s


@pytest.fixture(scope="session")
def pipeline(settings):
    return RAGPipeline(settings)


@pytest.fixture(scope="session")
def report():
    """Collects per-question results and writes them to reports/ at the end."""
    data: dict = {}
    yield data
    REPORTS_DIR.mkdir(exist_ok=True)
    for name, rows in data.items():
        (REPORTS_DIR / f"{name}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    flush()
