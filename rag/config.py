"""Central settings. Values come from .env and can be overridden per call
(promptfoo uses overrides to compare e.g. top_k=3 vs top_k=5)."""
from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DOCS_DIR = ROOT / "data" / "docs"
GOLDEN_FILE = ROOT / "data" / "golden" / "golden_set.yaml"
CHROMA_DIR = ROOT / ".chroma"
REPORTS_DIR = ROOT / "reports"


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    agent_model: str = _env("AGENT_MODEL", "claude-opus-5-5")
    judge_model: str = _env("JUDGE_MODEL", "claude-opus-5-5")
    top_k: int = int(_env("TOP_K", "5"))
    chunk_size: int = int(_env("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(_env("CHUNK_OVERLAP", "100"))
    retrieval_mode: str = _env("RETRIEVAL_MODE", "agentic")  # "vector" | "agentic"

    def with_overrides(self, **overrides) -> "Settings":
        clean = {k: v for k, v in overrides.items() if v is not None and k in self.__dataclass_fields__}
        for key in ("top_k", "chunk_size", "chunk_overlap"):
            if key in clean:
                clean[key] = int(clean[key])
        return replace(self, **clean)


def get_settings(**overrides) -> Settings:
    return Settings().with_overrides(**overrides)
