"""Corpus catalog, document lookup, and stale-index checks."""

from __future__ import annotations

from pathlib import Path

from citewell.corpus import (
    corpus_fingerprint,
    document_digest,
    load_corpus,
    normalize_collection,
    normalize_tag,
    parse_collection,
    parse_front_matter,
    parse_tags,
)
from citewell.ingest import load_manifest
from citewell.models import Document
from citewell.paths import default_corpus_dir, default_index_dir


def excerpt(text: str, limit: int = 180) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    clipped = compact[: limit - 1].rsplit(" ", 1)[0]
    return f"{clipped}…"


def catalog_entry(document: Document, *, chunk_count: int | None = None) -> dict[str, object]:
    return {
        "doc_id": document.doc_id,
        "title": document.title,
        "path": Path(document.path).name,
        "sha256": document_digest(document),
        "chars": len(document.text),
        "words": len(document.text.split()),
        "chunk_count": chunk_count,
        "excerpt": excerpt(document.text),
        "tags": list(document.tags),
        "collection": document.collection,
    }


def build_catalog(
    corpus_dir: Path | None = None,
    index_dir: Path | None = None,
    *,
    tag: str | None = None,
    collection: str | None = None,
) -> dict[str, object]:
    corpus_dir = corpus_dir or default_corpus_dir()
    index_dir = index_dir or default_index_dir()
    documents = load_corpus(corpus_dir)
    all_tags: list[str] = []
    seen_tags: set[str] = set()
    all_collections: list[str] = []
    seen_collections: set[str] = set()
    for document in documents:
        for item in document.tags:
            if item not in seen_tags:
                seen_tags.add(item)
                all_tags.append(item)
        if document.collection and document.collection not in seen_collections:
            seen_collections.add(document.collection)
            all_collections.append(document.collection)
    selected = None
    selected_collection = None
    listed = documents
    if tag is not None and str(tag).strip():
        selected = normalize_tag(tag)
        listed = [document for document in listed if selected in document.tags]
    if collection is not None and str(collection).strip():
        selected_collection = normalize_collection(collection)
        listed = [document for document in listed if document.collection == selected_collection]
    chunk_counts: dict[str, int] = {}
    fingerprint = corpus_fingerprint(documents)
    indexed_fingerprint: str | None = None
    stale = True
    try:
        manifest = load_manifest(index_dir)
        indexed_fingerprint = str(manifest.get("corpus_fingerprint") or "") or None
        stale = indexed_fingerprint != fingerprint
        for item in manifest.get("documents", []):
            if isinstance(item, dict) and item.get("doc_id"):
                chunk_counts[str(item["doc_id"])] = int(item.get("chunk_count") or 0)
    except (FileNotFoundError, ValueError, TypeError):
        stale = True
    return {
        "corpus_dir": str(corpus_dir),
        "document_count": len(listed),
        "corpus_fingerprint": fingerprint,
        "index_fingerprint": indexed_fingerprint,
        "stale": stale,
        "tag": selected,
        "tags": all_tags,
        "collection": selected_collection,
        "collections": all_collections,
        "documents": [
            catalog_entry(doc, chunk_count=chunk_counts.get(doc.doc_id)) for doc in listed
        ],
    }


def get_document(doc_id: str, corpus_dir: Path | None = None) -> Document:
    corpus_dir = corpus_dir or default_corpus_dir()
    for document in load_corpus(corpus_dir):
        if document.doc_id == doc_id:
            return document
    raise FileNotFoundError(f"Unknown document id: {doc_id}")


def document_payload(document: Document) -> dict[str, object]:
    return {
        "doc_id": document.doc_id,
        "title": document.title,
        "path": Path(document.path).name,
        "sha256": document_digest(document),
        "chars": len(document.text),
        "words": len(document.text.split()),
        "text": document.text,
        "excerpt": excerpt(document.text),
        "tags": list(document.tags),
        "collection": document.collection,
    }


def validate_corpus(corpus_dir: Path | None = None) -> dict[str, object]:
    corpus_dir = corpus_dir or default_corpus_dir()
    issues: list[str] = []
    if not corpus_dir.is_dir():
        return {
            "ok": False,
            "document_count": 0,
            "issues": [f"Corpus directory not found: {corpus_dir}"],
        }
    paths = sorted(corpus_dir.glob("*.md"))
    if not paths:
        issues.append(f"No markdown documents in {corpus_dir}")
    for path in paths:
        raw = path.read_text(encoding="utf-8")
        meta, body = parse_front_matter(raw)
        if not raw.lstrip("\ufeff").startswith("---"):
            issues.append(f"{path.name}: missing YAML front matter")
        if not str(meta.get("id") or "").strip():
            issues.append(f"{path.name}: front matter is missing id")
        if not str(meta.get("title") or "").strip():
            issues.append(f"{path.name}: front matter is missing title")
        if not body.strip():
            issues.append(f"{path.name}: empty body")
        try:
            parse_tags(meta.get("tags"))
        except ValueError as exc:
            issues.append(f"{path.name}: {exc}")
        try:
            parse_collection(meta.get("collection"))
        except ValueError as exc:
            issues.append(f"{path.name}: {exc}")
    documents: list[Document] = []
    try:
        documents = load_corpus(corpus_dir)
    except (FileNotFoundError, ValueError) as exc:
        issues.append(str(exc))
    return {
        "ok": not issues,
        "document_count": len(documents),
        "corpus_fingerprint": corpus_fingerprint(documents) if documents else None,
        "issues": issues,
    }


def index_is_stale(
    corpus_dir: Path | None = None,
    index_dir: Path | None = None,
    *,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> bool:
    """True when the persisted manifest does not match the live corpus."""
    corpus_dir = corpus_dir or default_corpus_dir()
    index_dir = index_dir or default_index_dir()
    try:
        documents = load_corpus(corpus_dir)
        manifest = load_manifest(index_dir)
    except (FileNotFoundError, ValueError):
        return True
    if str(manifest.get("corpus_fingerprint") or "") != corpus_fingerprint(documents):
        return True
    if chunk_size is not None and int(manifest.get("chunk_size") or 0) != chunk_size:
        return True
    if chunk_overlap is not None and int(manifest.get("chunk_overlap") or 0) != chunk_overlap:
        return True
    return False
