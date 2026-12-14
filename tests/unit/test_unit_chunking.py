"""Unit tests for markdown chunking in rag/store.py (no embeddings needed)."""
import pytest

from rag.config import get_settings
from rag.store import _split_sections, _window, chunk_document, load_chunks

pytestmark = pytest.mark.unit


def test_sections_split_on_headings():
    md = "# Title\n\nIntro text that is comfortably longer than eighty characters so it stays its own section ok.\n\n## A\n\n" + "a " * 60 + "\n\n## B\n\n" + "b " * 60
    parts = _split_sections(md)
    assert len(parts) == 3
    assert parts[1].startswith("## A") and parts[2].startswith("## B")


def test_tiny_heading_only_section_is_merged_forward():
    md = "# Title\n\n## Real section\n\n" + "content " * 30
    parts = _split_sections(md)
    assert len(parts) == 1 and parts[0].startswith("# Title")


def test_window_short_text_is_one_chunk():
    assert _window("short", 800, 100) == ["short"]


def test_window_long_text_overlaps_and_terminates():
    text = ". ".join(f"Sentence number {i}" for i in range(200))
    pieces = _window(text, 200, 40)
    assert len(pieces) > 1
    assert all(0 < len(p) <= 200 for p in pieces)
    assert "Sentence number 199" in pieces[-1]  # nothing lost at the end


def test_window_without_break_points_still_terminates():
    pieces = _window("x" * 1000, 100, 99)  # worst case: overlap almost equals size
    assert pieces and "".join(pieces).count("x") >= 1000


def test_chunk_ids_and_title_prefix():
    md = "# Refund policy\n\n" + "Refunds are possible. " * 5 + "\n\n## Annual plans\n\n" + "Annual plans detail. " * 20
    chunks = chunk_document("refund-policy", md, 800, 100)
    assert [c.chunk_id for c in chunks] == [f"refund-policy#{i}" for i in range(len(chunks))]
    assert all(c.doc_id == "refund-policy" and c.title == "Refund policy" for c in chunks)
    assert all(c.text.startswith("# Refund policy") or c.text.startswith("[Refund policy]") for c in chunks)


def test_title_falls_back_to_doc_id_without_h1():
    chunks = chunk_document("no-title", "just some body text " * 10, 800, 100)
    assert chunks[0].title == "no-title"


def test_load_chunks_strips_front_matter_and_skips_nothing(tmp_path):
    (tmp_path / "a.md").write_text("---\nsource: http://x\ntitle: A\n---\n# A\n\n" + "alpha " * 40, encoding="utf-8")
    chunks = load_chunks(get_settings(), docs_dir=tmp_path)
    assert chunks and all("source: http" not in c.text for c in chunks)


def test_load_chunks_empty_dir(tmp_path):
    assert load_chunks(get_settings(), docs_dir=tmp_path) == []
