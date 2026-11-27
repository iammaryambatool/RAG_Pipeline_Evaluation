"""Loads the golden dataset (data/golden/golden_set.yaml)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import yaml

from rag.config import DOCS_DIR, GOLDEN_FILE


@dataclass
class GoldenCase:
    id: str
    question: str
    expected_docs: list[str]
    expected_answer: str
    tags: list[str] = field(default_factory=list)


def load_golden(path=GOLDEN_FILE, ids: list[str] | None = None) -> list[GoldenCase]:
    """Load the golden set. Set GOLDEN_IDS (comma-separated, e.g. "va01,va15") to run
    only those questions - handy for cheap pilot runs of the paid judge tests."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    cases = [GoldenCase(**item) for item in raw]
    wanted = ids or [i.strip() for i in os.getenv("GOLDEN_IDS", "").split(",") if i.strip()]
    if wanted:
        unknown = set(wanted) - {c.id for c in cases}
        if unknown:
            raise ValueError(f"GOLDEN_IDS not in golden set: {sorted(unknown)}")
        cases = [c for c in cases if c.id in wanted]
    known = {p.stem for p in DOCS_DIR.glob("*.md")}
    for case in cases:
        missing = set(case.expected_docs) - known
        if missing:
            raise ValueError(f"{case.id}: expected_docs not found in data/docs: {sorted(missing)}")
    return cases
