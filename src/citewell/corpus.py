"""Load markdown notes with YAML front matter."""

from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

from citewell.models import Document


def parse_front_matter(raw: str) -> tuple[dict[str, object], str]:
    """Split optional YAML front matter from the markdown body."""
    text = raw.lstrip("\ufeff")
    if not text.startswith("---"):
        return {}, text
    rest = text[3:]
    if rest.startswith("\r\n"):
        rest = rest[2:]
    elif rest.startswith("\n"):
        rest = rest[1:]
    marker = "\n---"
    idx = rest.find(marker)
    if idx < 0:
        return {}, text
    header = rest[:idx]
    body = rest[idx + len(marker) :]
    if body.startswith("\r\n"):
        body = body[2:]
    elif body.startswith("\n"):
        body = body[1:]
    loaded = yaml.safe_load(header) or {}
    if not isinstance(loaded, dict):
        raise ValueError("Front matter must be a mapping")
    return loaded, body.strip()


def load_document(path: Path) -> Document:
    raw = path.read_text(encoding="utf-8")
    meta, body = parse_front_matter(raw)
    doc_id = str(meta.get("id") or path.stem)
    title = str(meta.get("title") or doc_id.replace("-", " ").title())
    if not body:
        raise ValueError(f"Document {path} has an empty body")
    return Document(doc_id=doc_id, title=title, path=str(path), text=body)


def document_digest(document: Document) -> str:
    """Stable content hash for a loaded document."""
    payload = f"{document.doc_id}\n{document.title}\n{document.text}".encode()
    return hashlib.sha256(payload).hexdigest()


def corpus_fingerprint(documents: list[Document]) -> str:
    """Hash of document ids and content digests, in corpus order."""
    joined = "\n".join(f"{doc.doc_id}:{document_digest(doc)}" for doc in documents)
    return hashlib.sha256(joined.encode()).hexdigest()


def load_corpus(corpus_dir: Path) -> list[Document]:
    if not corpus_dir.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")
    paths = sorted(corpus_dir.glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"No markdown documents in {corpus_dir}")
    documents = [load_document(path) for path in paths]
    ids = [doc.doc_id for doc in documents]
    duplicates = {doc_id for doc_id in ids if ids.count(doc_id) > 1}
    if duplicates:
        raise ValueError(f"Duplicate document ids: {sorted(duplicates)}")
    return documents
