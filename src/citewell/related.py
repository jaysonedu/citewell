"""Find handbook notes related to one open source."""

from __future__ import annotations

from pathlib import Path

from citewell.catalog import excerpt, get_document
from citewell.corpus import load_corpus
from citewell.embeddings import Embedder
from citewell.index import HybridIndex
from citewell.models import Document
from citewell.paths import default_corpus_dir
from citewell.retrieve import search

DEFAULT_LIMIT = 5
MAX_LIMIT = 12
QUERY_WORDS = 80


def related_query(document: Document) -> str:
    words = document.text.split()[:QUERY_WORDS]
    body = " ".join(words)
    title = str(document.title or "").strip()
    query = " ".join(part for part in (title, body) if part).strip()
    if not query:
        raise ValueError("Related-source query is empty")
    return query


def related_sources(
    index: HybridIndex,
    embedder: Embedder,
    doc_id: str,
    *,
    k: int = DEFAULT_LIMIT,
    mode: str = "hybrid",
    corpus_dir: Path | None = None,
) -> dict[str, object]:
    if not 1 <= int(k) <= MAX_LIMIT:
        raise ValueError(f"k must be between 1 and {MAX_LIMIT}")
    corpus_dir = corpus_dir or default_corpus_dir()
    document = get_document(doc_id, corpus_dir)
    documents = load_corpus(corpus_dir)
    allowed = {item.doc_id for item in documents if item.doc_id != document.doc_id}
    query = related_query(document)
    hits = []
    if allowed:
        hits = search(
            index,
            query,
            embedder,
            k=int(k),
            mode=mode,
            max_per_doc=1,
            allowed_doc_ids=allowed,
        )
    catalog = {item.doc_id: item for item in documents}
    related: list[dict[str, object]] = []
    seen: set[str] = set()
    for hit in hits:
        other_id = hit.chunk.doc_id
        if other_id in seen or other_id == document.doc_id:
            continue
        seen.add(other_id)
        other = catalog.get(other_id)
        related.append(
            {
                "doc_id": other_id,
                "title": other.title if other is not None else hit.chunk.title,
                "excerpt": excerpt(other.text) if other is not None else excerpt(hit.chunk.text),
                "collection": other.collection if other is not None else "",
                "tags": list(other.tags) if other is not None else [],
                "rank": len(related) + 1,
                "score": hit.score,
                "chunk_id": hit.chunk.chunk_id,
            }
        )
        if len(related) >= int(k):
            break
    return {
        "doc_id": document.doc_id,
        "title": document.title,
        "query": query,
        "mode": mode,
        "k": int(k),
        "count": len(related),
        "related": related,
    }
