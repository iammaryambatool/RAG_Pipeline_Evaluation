"""Index build / cache / invalidation, using the fake embedder and a temp corpus."""
import pytest

from rag import store
from rag.config import get_settings

pytestmark = pytest.mark.integration


def test_index_is_built_cached_on_disk_and_reused(corpus, monkeypatch):
    s = get_settings()
    first = store.get_index(s)
    assert len(list(store.CACHE_DIR.glob("*.npz"))) == 1
    assert first.count() >= 3  # at least one chunk per document

    store._indexes.clear()  # simulate a new process: must load from disk, not re-embed

    def no_embedding(texts):
        raise AssertionError("corpus was re-embedded instead of loaded from the cache")

    monkeypatch.setattr(store, "embed", no_embedding)
    second = store.get_index(s)
    assert second.count() == first.count()


def test_changing_a_document_creates_a_new_index(corpus):
    s = get_settings()
    store.get_index(s)
    (corpus / "shipping.md").write_text("# Shipping\n\nNow we also ship by drone.", encoding="utf-8")
    store.get_index(s)
    assert len(list(store.CACHE_DIR.glob("*.npz"))) == 2


def test_different_chunk_settings_get_separate_indexes(corpus):
    store.get_index(get_settings(chunk_size=400, chunk_overlap=50))
    store.get_index(get_settings(chunk_size=800, chunk_overlap=100))
    assert len(list(store.CACHE_DIR.glob("*.npz"))) == 2


def test_empty_corpus_raises_clear_error(corpus):
    for f in corpus.glob("*.md"):
        f.unlink()
    with pytest.raises(RuntimeError, match="No markdown files"):
        store.get_index(get_settings())


def test_search_ranks_the_matching_doc_first(corpus):
    hits = store.vector_search(get_settings(), "can I get a refund on an annual plan", 3)
    assert hits[0]["doc_id"] == "refund-policy"
    assert hits == sorted(hits, key=lambda h: -h["similarity"])


def test_search_n_larger_than_index_is_safe(corpus):
    assert len(store.vector_search(get_settings(), "shipping", 1000)) <= store.get_index(get_settings()).count()
