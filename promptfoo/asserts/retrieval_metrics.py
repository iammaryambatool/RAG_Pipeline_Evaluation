"""promptfoo Python assertion: Hit@k, Recall@k, Precision@k, MRR, nDCG.

Passes when at least one expected doc was retrieved (Hit@k = 1). All five
scores show up as named scores in the promptfoo viewer.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evals.metrics import score_all  # noqa: E402


def get_assert(output, context):
    meta = context.get("metadata") or (context.get("providerResponse") or {}).get("metadata") or {}
    expected = context["vars"]["expected_docs"]
    if isinstance(expected, str):
        expected = [d.strip() for d in expected.split(",") if d.strip()]
    retrieved = meta.get("doc_ids", [])
    k = int(meta.get("top_k", len(retrieved) or 1))
    scores = score_all(retrieved, set(expected), k)
    return {
        "pass": scores["hit"] == 1.0,
        "score": scores["recall"],
        "reason": f"expected={expected} retrieved={retrieved} | "
                  + " ".join(f"{n}={v:.2f}" for n, v in scores.items()),
        "named_scores": {f"{n}@k" if n != "mrr" else "mrr": v for n, v in scores.items()},
    }
