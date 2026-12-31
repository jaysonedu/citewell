from pathlib import Path

import numpy as np

from citewell.embeddings import HashingEmbedder
from citewell.fusion import reciprocal_rank_fusion
from citewell.paths import default_corpus_dir
from citewell.rerank import try_reranker
from citewell.retrieve import ingest_and_index, search_bm25, search_dense, search_hybrid


def test_hashing_embedder_is_deterministic_and_normalized() -> None:
    encoder = HashingEmbedder()
    first = encoder.encode(["hybrid retrieval with citations"])
    second = encoder.encode(["hybrid retrieval with citations"])
    assert first.shape == (1, encoder.dim)
    np.testing.assert_allclose(first, second)
    np.testing.assert_allclose(np.linalg.norm(first, axis=1), [1.0], atol=1e-5)


def test_rrf_promotes_ids_found_by_both_lists() -> None:
    fused = reciprocal_rank_fusion(
        [
            ["a", "b", "c"],
            ["c", "a", "d"],
        ]
    )
    ids = [item_id for item_id, _ in fused]
    assert ids[0] == "a"
    assert "c" in ids[:3]
    assert set(ids) == {"a", "b", "c", "d"}


def test_hybrid_search_returns_ranked_hits(tmp_path: Path) -> None:
    index = ingest_and_index(
        default_corpus_dir(),
        tmp_path,
        embedder_name="hash",
        size=80,
        overlap=20,
    )
    encoder = HashingEmbedder()
    query = "How does BM25 length normalization work?"
    bm25_hits = search_bm25(index, query, k=5)
    dense_hits = search_dense(index, query, encoder, k=5)
    hybrid_hits = search_hybrid(index, query, encoder, k=5, rerank=False)
    assert bm25_hits
    assert dense_hits
    assert hybrid_hits
    assert hybrid_hits[0].rank == 1
    assert hybrid_hits[0].source == "hybrid"
    assert any(hit.chunk.doc_id == "bm25" for hit in hybrid_hits)


def test_rerank_flag_without_model_keeps_hybrid_source(tmp_path: Path) -> None:
    index = ingest_and_index(default_corpus_dir(), tmp_path, embedder_name="hash")
    encoder = HashingEmbedder()
    hits = search_hybrid(index, "citation hit rate", encoder, k=3, rerank=True)
    assert hits
    if try_reranker(True) is None:
        assert hits[0].source == "hybrid"
    else:
        assert hits[0].source in {"hybrid", "hybrid+rerank"}


def test_encoder_mismatch_is_rejected(tmp_path: Path) -> None:
    index = ingest_and_index(default_corpus_dir(), tmp_path, embedder_name="hash")

    class Other:
        name = "other"
        dim = 384

        def encode(self, texts: list[str]) -> np.ndarray:
            return HashingEmbedder().encode(texts)

    try:
        search_dense(index, "chunk overlap", Other(), k=3)
        raise AssertionError("expected encoder mismatch to fail")
    except ValueError as exc:
        assert "encoder" in str(exc).lower()
