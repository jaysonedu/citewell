"""Ingest a markdown corpus into a chunk table on disk."""

from __future__ import annotations

import json
from pathlib import Path

from citewell.chunking import chunk_corpus
from citewell.corpus import corpus_fingerprint, document_digest, load_corpus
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
    chunk_counts: dict[str, int] = {}
    for chunk in chunks:
        chunk_counts[chunk.doc_id] = chunk_counts.get(chunk.doc_id, 0) + 1
    manifest = {
        "corpus_dir": str(corpus_dir),
        "document_count": len(documents),
        "chunk_count": len(chunks),
        "chunk_size": size,
        "chunk_overlap": overlap,
        "corpus_fingerprint": corpus_fingerprint(documents),
        "documents": [
            {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "path": Path(doc.path).name,
                "sha256": document_digest(doc),
                "chars": len(doc.text),
                "words": len(doc.text.split()),
                "chunk_count": chunk_counts.get(doc.doc_id, 0),
            }
            for doc in documents
        ],
    }
    (index_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return documents, chunks


def load_manifest(index_dir: Path | None = None) -> dict[str, object]:
    index_dir = index_dir or default_index_dir()
    path = index_dir / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"No ingest manifest in {index_dir}. Run ingest first.")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Manifest is not an object: {path}")
    return loaded
