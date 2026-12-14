"""Ingestion (markdown -> chunks) and the vector index.

Each chunk ID looks like `<doc_id>#<n>`, where doc_id is the markdown file name
without `.md`. The golden dataset refers to doc_ids, so retrieval can be scored
at document level.

Embeddings use the local all-MiniLM-L6-v2 ONNX model that ships with chromadb,
so no embedding API key is needed. One index is kept per chunking setting so
promptfoo can compare chunk sizes without re-embedding every run.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .config import CACHE_DIR, DOCS_DIR, Settings

# Only Chroma's embedding model is used (not its database); keep its telemetry off and quiet.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str


def _split_sections(markdown: str, min_chars: int = 80) -> list[str]:
    """Split on headings so a chunk rarely mixes two topics. Tiny sections
    (e.g. a lone '# Title' line) are merged into the section after them."""
    parts = [p.strip() for p in re.split(r"(?m)^(?=#{1,4} )", markdown) if p.strip()]
    merged: list[str] = []
    carry = ""
    for part in parts:
        part = f"{carry}\n\n{part}".strip() if carry else part
        if len(part) < min_chars:
            carry = part
            continue
        merged.append(part)
        carry = ""
    if carry:
        if merged:
            merged[-1] = f"{merged[-1]}\n\n{carry}"
        else:
            merged.append(carry)
    return merged


def _window(text: str, size: int, overlap: int) -> list[str]:
    if len(text) <= size:
        return [text]
    out, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):  # prefer to break at a paragraph or sentence boundary
            cut = max(text.rfind("\n\n", start, end), text.rfind(". ", start, end))
            if cut > start + size // 2:
                end = cut + 1
        out.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in out if c]


def chunk_document(doc_id: str, markdown: str, size: int, overlap: int) -> list[Chunk]:
    title_match = re.search(r"(?m)^# (.+)$", markdown)
    title = title_match.group(1).strip() if title_match else doc_id
    pieces: list[str] = []
    for section in _split_sections(markdown):
        pieces.extend(_window(section, size, overlap))
    # Prefix the doc title so a chunk like "## Annual plans ..." still says what it belongs to.
    return [Chunk(f"{doc_id}#{i}", doc_id, title, t if t.startswith(f"# {title}") else f"[{title}]\n{t}")
            for i, t in enumerate(pieces)]


def load_chunks(settings: Settings, docs_dir: Path | None = None) -> list[Chunk]:
    docs_dir = docs_dir or DOCS_DIR  # resolved at call time so tests can point it elsewhere
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        text = re.sub(r"(?s)\A---\n.*?\n---\n", "", text)  # drop front matter
        chunks.extend(chunk_document(path.stem, text, settings.chunk_size, settings.chunk_overlap))
    return chunks


def _corpus_fingerprint(docs_dir: Path | None = None) -> str:
    docs_dir = docs_dir or DOCS_DIR
    h = hashlib.sha1()
    for path in sorted(docs_dir.glob("*.md")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:10]


@lru_cache(maxsize=1)
def _embedder():
    # Chroma's bundled ONNX all-MiniLM-L6-v2 model (downloaded once to ~/.cache/chroma).
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
    return DefaultEmbeddingFunction()


def embed(texts: list[str]) -> np.ndarray:
    vectors: list = []
    for i in range(0, len(texts), 32):
        vectors.extend(_embedder()(texts[i : i + 32]))
    arr = np.asarray(vectors, dtype=np.float32)
    return arr / np.clip(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12, None)  # unit length -> dot = cosine


class VectorIndex:
    """Brute-force cosine search over normalised embeddings. Exact (no approximate
    index), so results are fully deterministic, and fast enough for thousands of chunks.
    (Replaces Chroma's hnswlib index, which crashes on this Windows build.)"""

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        self.chunks = chunks
        self.vectors = vectors

    def count(self) -> int:
        return len(self.chunks)

    def search(self, query: str, n: int) -> list[dict]:
        sims = self.vectors @ embed([query])[0]
        top = np.argsort(-sims)[: min(n, len(self.chunks))]
        return [{"chunk_id": self.chunks[i].chunk_id, "doc_id": self.chunks[i].doc_id, "title": self.chunks[i].title,
                 "text": self.chunks[i].text, "similarity": round(float(sims[i]), 4)} for i in top]


_indexes: dict[str, VectorIndex] = {}


def get_index(settings: Settings, rebuild: bool = False) -> VectorIndex:
    """Index for these chunk settings, cached on disk in .cache/ and rebuilt
    automatically when the docs change (the file name carries a corpus fingerprint)."""
    name = f"docs_cs{settings.chunk_size}_ov{settings.chunk_overlap}_{_corpus_fingerprint()}"
    if name in _indexes and not rebuild:
        return _indexes[name]
    path = CACHE_DIR / f"{name}.npz"
    if path.exists() and not rebuild:
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["chunks"]))
        index = VectorIndex([Chunk(**m) for m in meta], data["vectors"])
    else:
        chunks = load_chunks(settings)
        if not chunks:
            raise RuntimeError(f"No markdown files found in {DOCS_DIR}")
        index = VectorIndex(chunks, embed([c.text for c in chunks]))
        CACHE_DIR.mkdir(exist_ok=True)
        np.savez(path, vectors=index.vectors, chunks=np.array(json.dumps([asdict(c) for c in chunks])))
    _indexes[name] = index
    return index


def vector_search(settings: Settings, query: str, n: int) -> list[dict]:
    return get_index(settings).search(query, n)
