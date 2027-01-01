"""BM25, dense, and hybrid retrieval over a persisted index."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from citewell.diversity import DEFAULT_MAX_PER_DOC, diversify_hits
from citewell.embeddings import Embedder, encoders_aligned, get_embedder
from citewell.fusion import reciprocal_rank_fusion
from citewell.index import HybridIndex, build_index, load_index, save_index
from citewell.ingest import ingest_corpus
from citewell.models import Hit
from citewell.passage_rerank import rerank_passages
from citewell.paths import default_corpus_dir, default_index_dir
from citewell.rerank import try_reranker

RETRIEVAL_MODES = ("bm25", "dense", "hybrid")


def ingest_and_index(
    corpus_dir: Path | None = None,
    index_dir: Path | None = None,
    *,
    embedder_name: str = "hash",
    embedder: Embedder | None = None,
    size: int = 120,
    overlap: int = 30,
) -> HybridIndex:
    corpus_dir = corpus_dir or default_corpus_dir()
    index_dir = index_dir or default_index_dir()
    _, chunks = ingest_corpus(corpus_dir, index_dir, size=size, overlap=overlap)
    embedder = embedder or get_embedder(embedder_name)
    index = build_index(chunks, embedder, chunk_size=size, chunk_overlap=overlap)
    save_index(index, index_dir)
    return index


def normalize_mode(mode: str) -> str:
    key = mode.strip().lower()
    if key not in RETRIEVAL_MODES:
        raise ValueError(f"Unknown retrieval mode: {mode}")
    return key


def _rank_lookup(ranked: list[tuple[str, float]]) -> dict[str, tuple[int, float]]:
    lookup: dict[str, tuple[int, float]] = {}
    for rank, (chunk_id, score) in enumerate(ranked, start=1):
        lookup[chunk_id] = (rank, float(score))
    return lookup


def bm25_ranking(index: HybridIndex, query: str) -> list[tuple[str, float]]:
    """Full BM25 order, including zero-score chunks, for debug ranks."""
    scores = index.bm25.scores(query)
    order = sorted(
        range(len(scores)),
        key=lambda i: (-scores[i], index.chunks[i].chunk_id),
    )
    return [(index.chunks[i].chunk_id, float(scores[i])) for i in order]


def dense_ranking(
    index: HybridIndex,
    query: str,
    embedder: Embedder,
) -> list[tuple[str, float]]:
    if not encoders_aligned(embedder.name, index.encoder_name):
        raise ValueError(
            f"Index encoder is {index.encoder_name}, but query encoder is {embedder.name}"
        )
    query_vec = embedder.encode([query])[0]
    scores = index.vectors @ query_vec
    order = np.argsort(-scores, kind="stable")
    return [(index.chunks[int(i)].chunk_id, float(scores[int(i)])) for i in order]


def _positive_bm25_pool(ranked: list[tuple[str, float]], pool: int) -> list[tuple[str, float]]:
    return [(chunk_id, score) for chunk_id, score in ranked if score > 0.0][:pool]


def _attach_debug(
    hit: Hit,
    *,
    bm25_map: dict[str, tuple[int, float]],
    dense_map: dict[str, tuple[int, float]],
    rrf_map: dict[str, float],
) -> Hit:
    chunk_id = hit.chunk.chunk_id
    bm25 = bm25_map.get(chunk_id)
    dense = dense_map.get(chunk_id)
    return hit.model_copy(
        update={
            "bm25_rank": None if bm25 is None else bm25[0],
            "bm25_score": None if bm25 is None else bm25[1],
            "dense_rank": None if dense is None else dense[0],
            "dense_score": None if dense is None else dense[1],
            "rrf_score": rrf_map.get(chunk_id),
        }
    )


def _hits_from_ids(
    index: HybridIndex,
    ranked_ids: list[tuple[str, float]],
    source: str,
    k: int,
    *,
    bm25_map: dict[str, tuple[int, float]] | None = None,
    dense_map: dict[str, tuple[int, float]] | None = None,
    rrf_map: dict[str, float] | None = None,
) -> list[Hit]:
    lookup = index.chunk_by_id()
    hits: list[Hit] = []
    for rank, (chunk_id, score) in enumerate(ranked_ids[:k], start=1):
        hit = Hit(chunk=lookup[chunk_id], score=float(score), rank=rank, source=source)
        if bm25_map is not None and dense_map is not None and rrf_map is not None:
            hit = _attach_debug(hit, bm25_map=bm25_map, dense_map=dense_map, rrf_map=rrf_map)
        hits.append(hit)
    return hits


def _debug_maps(
    index: HybridIndex,
    query: str,
    embedder: Embedder,
    *,
    pool: int,
    rrf_k: int,
) -> tuple[
    list[tuple[str, float]],
    list[tuple[str, float]],
    dict[str, tuple[int, float]],
    dict[str, tuple[int, float]],
    dict[str, float],
]:
    bm25_full = bm25_ranking(index, query)
    dense_full = dense_ranking(index, query, embedder)
    bm25_pool = _positive_bm25_pool(bm25_full, pool)
    dense_pool = dense_full[:pool]
    fused = reciprocal_rank_fusion(
        [
            [chunk_id for chunk_id, _ in bm25_pool],
            [chunk_id for chunk_id, _ in dense_pool],
        ],
        k=rrf_k,
    )
    return (
        bm25_full,
        dense_full,
        _rank_lookup(bm25_full),
        _rank_lookup(dense_full),
        dict(fused),
    )


def _candidate_limit(k: int, pool: int | None) -> int:
    return pool or max(k * 4, 12)


def search_bm25(
    index: HybridIndex,
    query: str,
    k: int = 5,
    *,
    max_per_doc: int = DEFAULT_MAX_PER_DOC,
) -> list[Hit]:
    fetch = _candidate_limit(k, None)
    ranked = _positive_bm25_pool(bm25_ranking(index, query), fetch)
    hits = _hits_from_ids(index, ranked, "bm25", fetch)
    return diversify_hits(hits, k, max_per_doc=max_per_doc)


def search_dense(
    index: HybridIndex,
    query: str,
    embedder: Embedder,
    k: int = 5,
    *,
    max_per_doc: int = DEFAULT_MAX_PER_DOC,
) -> list[Hit]:
    fetch = _candidate_limit(k, None)
    ranked = dense_ranking(index, query, embedder)[:fetch]
    hits = _hits_from_ids(index, ranked, "dense", fetch)
    return diversify_hits(hits, k, max_per_doc=max_per_doc)


def search_hybrid(
    index: HybridIndex,
    query: str,
    embedder: Embedder,
    *,
    k: int = 5,
    pool: int | None = None,
    rrf_k: int = 60,
    rerank: bool = False,
    max_per_doc: int = DEFAULT_MAX_PER_DOC,
) -> list[Hit]:
    return search(
        index,
        query,
        embedder,
        k=k,
        mode="hybrid",
        pool=pool,
        rrf_k=rrf_k,
        rerank=rerank,
        max_per_doc=max_per_doc,
    )


def search(
    index: HybridIndex,
    query: str,
    embedder: Embedder,
    *,
    k: int = 5,
    mode: str = "hybrid",
    pool: int | None = None,
    rrf_k: int = 60,
    rerank: bool = False,
    max_per_doc: int = DEFAULT_MAX_PER_DOC,
    allowed_doc_ids: set[str] | None = None,
    passage_rerank: bool = False,
) -> list[Hit]:
    if not query.strip():
        raise ValueError("Question is empty")
    mode = normalize_mode(mode)
    if k < 1:
        raise ValueError("k must be >= 1")
    if max_per_doc < 1:
        raise ValueError("max_per_doc must be >= 1")
    pool = _candidate_limit(k, pool)
    if allowed_doc_ids is not None:
        pool = max(pool, len(index.chunks))
    bm25_full, dense_full, bm25_map, dense_map, rrf_map = _debug_maps(
        index, query, embedder, pool=pool, rrf_k=rrf_k
    )
    debug = {"bm25_map": bm25_map, "dense_map": dense_map, "rrf_map": rrf_map}
    lookup = index.chunk_by_id()

    def _select(hits: list[Hit]) -> list[Hit]:
        if passage_rerank:
            hits = rerank_passages(query, hits, index.chunks)
        return diversify_hits(hits, k, max_per_doc=max_per_doc)

    def _allowed(chunk_id: str) -> bool:
        return allowed_doc_ids is None or lookup[chunk_id].doc_id in allowed_doc_ids

    if mode == "bm25":
        ordered = [
            item for item in _positive_bm25_pool(bm25_full, len(bm25_full)) if _allowed(item[0])
        ][:pool]
        hits = _hits_from_ids(index, ordered, "bm25", pool, **debug)
        return _select(hits)
    if mode == "dense":
        ordered = [item for item in dense_full if _allowed(item[0])][:pool]
        hits = _hits_from_ids(index, ordered, "dense", pool, **debug)
        return _select(hits)

    fused_ids = [(chunk_id, score) for chunk_id, score in rrf_map.items() if _allowed(chunk_id)]
    candidates = [lookup[chunk_id] for chunk_id, _ in fused_ids]
    reranker = try_reranker(rerank)
    if reranker is not None:
        reranked = reranker.rerank(query, candidates[:pool])
        ordered = [(chunk.chunk_id, score) for chunk, score in reranked]
        source = "hybrid+rerank"
    else:
        ordered = fused_ids
        source = "hybrid"
    hits = _hits_from_ids(index, ordered, source, pool, **debug)
    return _select(hits)


def hit_debug_dict(hit: Hit) -> dict[str, object]:
    return {
        "chunk_id": hit.chunk.chunk_id,
        "doc_id": hit.chunk.doc_id,
        "title": hit.chunk.title,
        "score": hit.score,
        "rank": hit.rank,
        "source": hit.source,
        "text": hit.chunk.text,
        "start": hit.chunk.start,
        "end": hit.chunk.end,
        "bm25_rank": hit.bm25_rank,
        "bm25_score": hit.bm25_score,
        "dense_rank": hit.dense_rank,
        "dense_score": hit.dense_score,
        "rrf_score": hit.rrf_score,
        "relevance": hit.relevance,
    }


def load_ready_index(index_dir: Path | None = None) -> HybridIndex:
    return load_index(index_dir)
