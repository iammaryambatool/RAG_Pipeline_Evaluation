"""promptfoo provider: runs our RAG pipeline for each test case.

Provider config (set per provider in the promptfoo YAML):
    mode:            "retrieve" (query + retriever agents only) or "ask" (all three agents)
    retrieval_mode:  "vector" or "agentic"
    top_k, chunk_size, chunk_overlap

Returned to promptfoo:
    output   - the answer (ask) or the retrieved doc IDs (retrieve)
    metadata - doc_ids, chunk texts (`context`), queries, Langfuse trace id
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Heavy imports (anthropic, chromadb, langfuse) happen inside the call, not at module
# load: promptfoo gives a Python worker only 30 s to start, and a cold import of these
# libraries takes ~13 s on this machine, so several workers starting together timed out.
_pipelines: dict = {}


def _pipeline(cfg: dict):
    from rag.config import get_settings
    from rag.pipeline import RAGPipeline

    key = tuple(sorted((k, str(v)) for k, v in cfg.items() if k != "basePath"))
    if key not in _pipelines:
        settings = get_settings(top_k=cfg.get("top_k"), chunk_size=cfg.get("chunk_size"),
                                chunk_overlap=cfg.get("chunk_overlap"), retrieval_mode=cfg.get("retrieval_mode"))
        _pipelines[key] = RAGPipeline(settings)
    return _pipelines[key]


def call_api(prompt, options, context):
    cfg = (options or {}).get("config", {}) or {}
    mode = cfg.get("mode", "ask")
    try:
        from rag.tracing import flush

        pipeline = _pipeline(cfg)
        run = pipeline.ask if mode == "ask" else pipeline.retrieve
        result = run(prompt, tags=["promptfoo", f"promptfoo-{mode}"])
        flush()
    except Exception as exc:  # surface errors in the promptfoo grid instead of crashing the run
        return {"error": f"{type(exc).__name__}: {exc}"}

    output = result.answer if mode == "ask" else ", ".join(result.doc_ids)
    return {
        "output": output,
        "metadata": {
            "doc_ids": result.doc_ids,
            "chunk_ids": [c.chunk_id for c in result.chunks],
            "context": [c.text for c in result.chunks],
            "queries": result.queries,
            "top_k": pipeline.settings.top_k,
            "trace_id": result.trace_id,
        },
    }
