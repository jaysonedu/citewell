"""Ingest a markdown corpus into a chunk table on disk."""

from __future__ import annotations

import json
from pathlib import Path

from citewell.chunking import chunk_corpus
from citewell.corpus import load_corpus
from citewell.models import Chunk, Document
from citewell.paths import default_corpus_dir, default_index_dir


def write_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(chunk.model_dump_json() + "\n")


def read_chunks(path: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                chunks.append(Chunk.model_validate_json(line))
    return chunks


def ingest_corpus(
    corpus_dir: Path | None = None,
    index_dir: Path | None = None,
    *,
    size: int = 120,
    overlap: int = 30,
) -> tuple[list[Document], list[Chunk]]:
    """Load documents, chunk them, and persist the chunk table plus a manifest."""
    corpus_dir = corpus_dir or default_corpus_dir()
    index_dir = index_dir or default_index_dir()
    documents = load_corpus(corpus_dir)
    chunks = chunk_corpus(documents, size=size, overlap=overlap)
    index_dir.mkdir(parents=True, exist_ok=True)
    write_chunks(chunks, index_dir / "chunks.jsonl")
    manifest = {
        "corpus_dir": str(corpus_dir),
        "document_count": len(documents),
        "chunk_count": len(chunks),
        "chunk_size": size,
        "chunk_overlap": overlap,
        "documents": [{"doc_id": doc.doc_id, "title": doc.title} for doc in documents],
    }
    (index_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return documents, chunks
