"""BM25, dense, and hybrid retrieval over a persisted index."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from citewell.embeddings import Embedder, get_embedder
from citewell.fusion import reciprocal_rank_fusion
from citewell.index import HybridIndex, build_index, load_index, save_index
from citewell.ingest import ingest_corpus
from citewell.models import Hit
from citewell.paths import default_corpus_dir, default_index_dir
from citewell.rerank import try_reranker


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


def _hits_from_ids(
    index: HybridIndex,
    ranked_ids: list[tuple[str, float]],
    source: str,
    k: int,
) -> list[Hit]:
    lookup = index.chunk_by_id()
    hits: list[Hit] = []
    for rank, (chunk_id, score) in enumerate(ranked_ids[:k], start=1):
        hits.append(Hit(chunk=lookup[chunk_id], score=float(score), rank=rank, source=source))
    return hits


def search_bm25(index: HybridIndex, query: str, k: int = 5) -> list[Hit]:
    ranked = index.bm25.search(query, k=k)
    pairs = [(index.chunks[idx].chunk_id, score) for idx, score in ranked]
    return _hits_from_ids(index, pairs, "bm25", k)


def search_dense(
    index: HybridIndex,
    query: str,
    embedder: Embedder,
    k: int = 5,
) -> list[Hit]:
    if embedder.name != index.encoder_name:
        raise ValueError(
            f"Index encoder is {index.encoder_name}, but query encoder is {embedder.name}"
        )
    query_vec = embedder.encode([query])[0]
    scores = index.vectors @ query_vec
    order = np.argsort(-scores, kind="stable")
    pairs = [(index.chunks[int(i)].chunk_id, float(scores[int(i)])) for i in order[:k]]
    return _hits_from_ids(index, pairs, "dense", k)


def search_hybrid(
    index: HybridIndex,
    query: str,
    embedder: Embedder,
    *,
    k: int = 5,
    pool: int | None = None,
    rrf_k: int = 60,
    rerank: bool = False,
) -> list[Hit]:
    if not query.strip():
        raise ValueError("Question is empty")
    pool = pool or max(k * 4, 12)
    bm25_hits = search_bm25(index, query, k=pool)
    dense_hits = search_dense(index, query, embedder, k=pool)
    fused = reciprocal_rank_fusion(
        [
            [hit.chunk.chunk_id for hit in bm25_hits],
            [hit.chunk.chunk_id for hit in dense_hits],
        ],
        k=rrf_k,
    )
    lookup = index.chunk_by_id()
    candidates = [lookup[chunk_id] for chunk_id, _ in fused]
    score_map = dict(fused)
    reranker = try_reranker(rerank)
    if reranker is not None:
        reranked = reranker.rerank(query, candidates[:pool])
        ordered = [(chunk.chunk_id, score) for chunk, score in reranked]
        source = "hybrid+rerank"
    else:
        ordered = [(chunk_id, score_map[chunk_id]) for chunk_id, _ in fused]
        source = "hybrid"
    return _hits_from_ids(index, ordered, source, k)


def load_ready_index(index_dir: Path | None = None) -> HybridIndex:
    return load_index(index_dir)
