from pathlib import Path

import pytest

from citewell.embeddings import HashingEmbedder
from citewell.paths import default_corpus_dir
from citewell.retrieve import ingest_and_index, normalize_mode, search, search_hybrid


def _index(tmp_path: Path):
    return ingest_and_index(default_corpus_dir(), tmp_path, embedder_name="hash")


def test_normalize_mode_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="mode"):
        normalize_mode("sparse")


def test_search_modes_return_matching_sources(tmp_path: Path) -> None:
    index = _index(tmp_path)
    encoder = HashingEmbedder()
    query = "How does BM25 length normalization work?"
    bm25_hits = search(index, query, encoder, k=4, mode="bm25")
    dense_hits = search(index, query, encoder, k=4, mode="dense")
    hybrid_hits = search(index, query, encoder, k=4, mode="hybrid")
    assert bm25_hits and dense_hits and hybrid_hits
    assert all(hit.source == "bm25" for hit in bm25_hits)
    assert all(hit.source == "dense" for hit in dense_hits)
    assert all(hit.source == "hybrid" for hit in hybrid_hits)
    assert any(hit.chunk.doc_id == "bm25" for hit in hybrid_hits)


def test_search_hits_include_debug_scores(tmp_path: Path) -> None:
    index = _index(tmp_path)
    encoder = HashingEmbedder()
    hits = search(index, "reciprocal rank fusion", encoder, k=3, mode="hybrid")
    assert hits
    for hit in hits:
        assert hit.bm25_rank is not None and hit.bm25_rank >= 1
        assert hit.bm25_score is not None
        assert hit.dense_rank is not None and hit.dense_rank >= 1
        assert hit.dense_score is not None
        assert hit.rrf_score is not None and hit.rrf_score > 0.0
        assert hit.rank >= 1


def test_hybrid_search_wrapper_keeps_debug_fields(tmp_path: Path) -> None:
    index = _index(tmp_path)
    hits = search_hybrid(index, "citation hit rate", HashingEmbedder(), k=3)
    assert hits[0].rrf_score is not None
    assert hits[0].bm25_rank is not None
    assert hits[0].dense_rank is not None


def test_k_limits_result_count(tmp_path: Path) -> None:
    index = _index(tmp_path)
    encoder = HashingEmbedder()
    hits = search(index, "chunk overlap", encoder, k=2, mode="hybrid")
    assert len(hits) == 2
    assert [hit.rank for hit in hits] == [1, 2]
