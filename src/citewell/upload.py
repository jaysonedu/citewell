"""Add a markdown note to the corpus and rebuild the index."""

from __future__ import annotations

import re
from pathlib import Path

from citewell.catalog import document_payload, get_document
from citewell.corpus import load_corpus, load_document, parse_front_matter
from citewell.embeddings import Embedder
from citewell.retrieve import ingest_and_index

SAFE_FILENAME = re.compile(r"^[a-z0-9][a-z0-9._-]*\.md$")
SAFE_DOC_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")


def upload_document(
    corpus_dir: Path,
    index_dir: Path,
    *,
    filename: str,
    text: str,
    embedder: Embedder,
    replace: bool = False,
) -> dict[str, object]:
    name = filename.strip()
    if not SAFE_FILENAME.fullmatch(name):
        raise ValueError("Filename must be a simple markdown name such as notes.md")
    if not text.strip():
        raise ValueError("Document text is empty")

    corpus_dir.mkdir(parents=True, exist_ok=True)
    target = corpus_dir / name
    if target.exists() and not replace:
        raise FileExistsError(f"Document already exists: {name}")

    staging = corpus_dir / f".{name}.upload"
    staging.write_text(text, encoding="utf-8")
    try:
        meta, _body = parse_front_matter(text)
        if not meta.get("id"):
            raise ValueError("Uploaded notes must include an id in the front matter")
        document = load_document(staging)
        if not SAFE_DOC_ID.fullmatch(document.doc_id):
            raise ValueError("Document id must be lowercase letters, digits, or hyphens")
        existing_ids = set()
        if any(corpus_dir.glob("*.md")):
            existing_ids = {doc.doc_id for doc in load_corpus(corpus_dir)}
        if target.exists():
            existing_ids.discard(load_document(target).doc_id)
        if document.doc_id in existing_ids:
            raise FileExistsError(f"Document id already exists: {document.doc_id}")
        staging.replace(target)
    except Exception:
        if staging.exists():
            staging.unlink()
        raise

    index = ingest_and_index(corpus_dir, index_dir, embedder=embedder)
    saved = get_document(document.doc_id, corpus_dir)
    payload = document_payload(saved)
    payload["filename"] = name
    payload["chunks"] = len(index.chunks)
    payload["reindexed"] = True
    return payload
