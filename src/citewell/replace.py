"""Replace an existing handbook note and rebuild the index."""

from __future__ import annotations

from pathlib import Path

from citewell.catalog import document_payload, get_document
from citewell.corpus import load_document, parse_front_matter
from citewell.embeddings import Embedder
from citewell.retrieve import ingest_and_index
from citewell.upload import SAFE_DOC_ID, SAFE_FILENAME


def replace_document(
    corpus_dir: Path,
    index_dir: Path,
    *,
    doc_id: str,
    text: str,
    embedder: Embedder,
    filename: str | None = None,
) -> dict[str, object]:
    wanted = doc_id.strip()
    if not SAFE_DOC_ID.fullmatch(wanted):
        raise ValueError("Document id must be lowercase letters, digits, or hyphens")
    if not text.strip():
        raise ValueError("Document text is empty")

    existing = get_document(wanted, corpus_dir)
    current_path = Path(existing.path)
    name = (filename or current_path.name).strip()
    if not SAFE_FILENAME.fullmatch(name):
        raise ValueError("Filename must be a simple markdown name such as notes.md")

    meta, _body = parse_front_matter(text)
    if not meta.get("id"):
        raise ValueError("Replacement notes must include an id in the front matter")
    if str(meta.get("id")).strip() != wanted:
        raise ValueError(f"Replacement id must stay {wanted}")

    staging = corpus_dir / f".{name}.replace"
    staging.write_text(text, encoding="utf-8")
    try:
        document = load_document(staging)
        if document.doc_id != wanted:
            raise ValueError(f"Replacement id must stay {wanted}")
        if not SAFE_DOC_ID.fullmatch(document.doc_id):
            raise ValueError("Document id must be lowercase letters, digits, or hyphens")
        target = corpus_dir / name
        if target.exists() and target.resolve() != current_path.resolve():
            raise FileExistsError(f"Document already exists: {name}")
        staging.replace(target)
        if current_path.resolve() != target.resolve() and current_path.exists():
            current_path.unlink()
    except Exception:
        if staging.exists():
            staging.unlink()
        raise

    index = ingest_and_index(corpus_dir, index_dir, embedder=embedder)
    saved = get_document(wanted, corpus_dir)
    payload = document_payload(saved)
    payload["filename"] = name
    payload["chunks"] = len(index.chunks)
    payload["reindexed"] = True
    payload["replaced"] = True
    payload["previous_sha256"] = document_payload(existing)["sha256"]
    return payload
