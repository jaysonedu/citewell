from pathlib import Path

import pytest

from citewell.diversity import diversify_hits, token_jaccard
from citewell.embeddings import HashingEmbedder
from citewell.models import Chunk, Hit
from citewell.paths import default_corpus_dir
from citewell.retrieve import ingest_and_index, search


def _hit(chunk_id: str, text: str, rank: int) -> Hit:
    doc_id = chunk_id.split("::")[0]
    chunk = Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        title=doc_id,
        text=text,
        start=0,
        end=len(text),
        ordinal=rank - 1,
    )
    return Hit(chunk=chunk, score=1.0 / rank, rank=rank, source="hybrid")


def test_jaccard_detects_overlapping_windows() -> None:
    left = "Overlap repeats trailing tokens so a boundary sentence stays intact."
    right = "Overlap repeats trailing tokens so a boundary sentence stays intact in one window."
    assert token_jaccard(left, right) > 0.7
    assert token_jaccard(left, "The weather is unrelated.") < 0.2


def test_diversify_caps_chunks_per_document() -> None:
    hits = [
        _hit("bm25::0", "BM25 rewards rare terms.", 1),
        _hit("bm25::1", "Length normalization uses parameter b.", 2),
        _hit("bm25::2", "Sparse retrieval misses paraphrases.", 3),
        _hit("chunking::0", "Windows overlap so a split sentence survives.", 4),
    ]
    chosen = diversify_hits(hits, k=3, max_per_doc=2)
    assert [hit.chunk.chunk_id for hit in chosen] == ["bm25::0", "bm25::1", "chunking::0"]
    assert [hit.rank for hit in chosen] == [1, 2, 3]


def test_diversify_skips_near_duplicate_windows() -> None:
    hits = [
        _hit("chunking::0", "Overlap repeats trailing tokens on a window boundary.", 1),
        _hit("chunking::1", "Overlap repeats trailing tokens on a window boundary today.", 2),
        _hit("bm25::0", "BM25 rewards rare query terms.", 3),
    ]
    chosen = diversify_hits(hits, k=2, max_per_doc=2, duplicate_jaccard=0.8)
    assert [hit.chunk.doc_id for hit in chosen] == ["chunking", "bm25"]


def test_diversify_rejects_invalid_cap() -> None:
    with pytest.raises(ValueError, match="max_per_doc"):
        diversify_hits([], k=3, max_per_doc=0)


def test_search_honors_max_per_doc(tmp_path: Path) -> None:
    index = ingest_and_index(default_corpus_dir(), tmp_path, embedder_name="hash")
    hits = search(
        index,
        "How does BM25 length normalization work?",
        HashingEmbedder(),
        k=4,
        mode="hybrid",
        max_per_doc=1,
    )
    doc_ids = [hit.chunk.doc_id for hit in hits]
    assert len(doc_ids) == len(set(doc_ids))
    assert any(doc_id == "bm25" for doc_id in doc_ids)
