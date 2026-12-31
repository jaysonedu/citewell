"""Persist and load a hybrid chunk index."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from citewell.bm25 import BM25Index
from citewell.embeddings import Embedder
from citewell.ingest import read_chunks, write_chunks
from citewell.models import Chunk
from citewell.paths import default_index_dir


@dataclass
class HybridIndex:
    chunks: list[Chunk]
    bm25: BM25Index
    vectors: np.ndarray
    encoder_name: str
    dim: int
    chunk_size: int
    chunk_overlap: int

    def chunk_by_id(self) -> dict[str, Chunk]:
        return {chunk.chunk_id: chunk for chunk in self.chunks}


def save_index(index: HybridIndex, index_dir: Path) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    write_chunks(index.chunks, index_dir / "chunks.jsonl")
    np.save(index_dir / "vectors.npy", index.vectors)
    meta = {
        "encoder_name": index.encoder_name,
        "dim": index.dim,
        "chunk_count": len(index.chunks),
        "chunk_size": index.chunk_size,
        "chunk_overlap": index.chunk_overlap,
    }
    (index_dir / "index.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def load_index(index_dir: Path | None = None) -> HybridIndex:
    index_dir = index_dir or default_index_dir()
    chunks_path = index_dir / "chunks.jsonl"
    vectors_path = index_dir / "vectors.npy"
    meta_path = index_dir / "index.json"
    if not chunks_path.is_file() or not vectors_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(
            f"No index in {index_dir}. Run ingest first."
        )
    chunks = read_chunks(chunks_path)
    vectors = np.load(vectors_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if vectors.shape[0] != len(chunks):
        raise ValueError("Vector matrix does not match chunk table")
    return HybridIndex(
        chunks=chunks,
        bm25=BM25Index(chunks),
        vectors=vectors.astype(np.float32),
        encoder_name=str(meta["encoder_name"]),
        dim=int(meta["dim"]),
        chunk_size=int(meta.get("chunk_size", 120)),
        chunk_overlap=int(meta.get("chunk_overlap", 30)),
    )


def build_index(
    chunks: list[Chunk],
    embedder: Embedder,
    *,
    chunk_size: int = 120,
    chunk_overlap: int = 30,
) -> HybridIndex:
    vectors = embedder.encode([chunk.text for chunk in chunks])
    return HybridIndex(
        chunks=chunks,
        bm25=BM25Index(chunks),
        vectors=vectors,
        encoder_name=embedder.name,
        dim=embedder.dim,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
