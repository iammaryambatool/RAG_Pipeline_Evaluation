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
CACHE_DIR = ROOT / ".cache"  # embedding index cache (.npz files)
REPORTS_DIR = ROOT / "reports"


class ConfigError(ValueError):
    """Raised when a setting in .env (or an override) is invalid."""


VALID_MODES = ("vector", "agentic")


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _env_int(name: str, default: str) -> int:
    raw = _env(name, default)
    try:
        return int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from None


@dataclass(frozen=True)
class Settings:
    agent_model: str = _env("AGENT_MODEL", "claude-opus-5-5")
    judge_model: str = _env("JUDGE_MODEL", "claude-opus-5-5")
    top_k: int = _env_int("TOP_K", "5")
    chunk_size: int = _env_int("CHUNK_SIZE", "800")
    chunk_overlap: int = _env_int("CHUNK_OVERLAP", "100")
    retrieval_mode: str = _env("RETRIEVAL_MODE", "agentic")  # "vector" | "agentic"

    def validate(self) -> "Settings":
        if self.retrieval_mode not in VALID_MODES:
            raise ConfigError(f"retrieval_mode must be one of {VALID_MODES}, got {self.retrieval_mode!r}")
        if self.top_k < 1:
            raise ConfigError(f"top_k must be >= 1, got {self.top_k}")
        if self.chunk_size < 50:
            raise ConfigError(f"chunk_size must be >= 50, got {self.chunk_size}")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ConfigError(f"chunk_overlap must be >= 0 and < chunk_size ({self.chunk_size}), got {self.chunk_overlap}")
        return self

    def with_overrides(self, **overrides) -> "Settings":
        clean = {k: v for k, v in overrides.items() if v is not None and k in self.__dataclass_fields__}
        for key in ("top_k", "chunk_size", "chunk_overlap"):
            if key in clean:
                try:
                    clean[key] = int(clean[key])
                except (TypeError, ValueError):
                    raise ConfigError(f"{key} must be an integer, got {clean[key]!r}") from None
        return replace(self, **clean).validate()


def get_settings(**overrides) -> Settings:
    return Settings().with_overrides(**overrides)  # validates the result
