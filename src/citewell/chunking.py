"""Word-window chunking with overlap and character spans."""

from __future__ import annotations

import re
from collections.abc import Iterable

from citewell.models import Chunk, Document

_TOKEN = re.compile(r"\S+")


def tokenize_spans(text: str) -> list[tuple[str, int, int]]:
    """Return whitespace tokens with character start and end offsets."""
    return [(match.group(0), match.start(), match.end()) for match in _TOKEN.finditer(text)]


def chunk_document(
    document: Document,
    *,
    size: int = 120,
    overlap: int = 30,
) -> list[Chunk]:
    """Split a document into overlapping word windows."""
    if size < 1:
        raise ValueError("chunk size must be >= 1")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    if overlap >= size:
        raise ValueError("overlap must be smaller than chunk size")

    tokens = tokenize_spans(document.text)
    if not tokens:
        return []

    chunks: list[Chunk] = []
    step = size - overlap
    start_idx = 0
    ordinal = 0
    while start_idx < len(tokens):
        window = tokens[start_idx : start_idx + size]
        char_start = window[0][1]
        char_end = window[-1][2]
        chunk_text = document.text[char_start:char_end]
        chunks.append(
            Chunk(
                chunk_id=f"{document.doc_id}::{ordinal}",
                doc_id=document.doc_id,
                title=document.title,
                text=chunk_text,
                start=char_start,
                end=char_end,
                ordinal=ordinal,
            )
        )
        ordinal += 1
        if start_idx + size >= len(tokens):
            break
        start_idx += step
    return chunks


def chunk_corpus(
    documents: Iterable[Document],
    *,
    size: int = 120,
    overlap: int = 30,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(chunk_document(document, size=size, overlap=overlap))
    return chunks
