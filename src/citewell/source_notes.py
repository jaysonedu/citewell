"""Keep a personal note on an open source document."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from citewell.paths import default_source_notes_path

NOTE_MAX_LENGTH = 2000
DOC_ID_MAX_LENGTH = 80


def normalize_doc_id(doc_id: str) -> str:
    cleaned = str(doc_id or "").strip()
    if not cleaned:
        raise ValueError("Document id is empty")
    if len(cleaned) > DOC_ID_MAX_LENGTH:
        raise ValueError(f"Document id is longer than {DOC_ID_MAX_LENGTH} characters")
    return cleaned


def normalize_note(text: str) -> str:
    cleaned = str(text or "").strip()
    if not cleaned:
        raise ValueError("Source note is empty")
    if len(cleaned) > NOTE_MAX_LENGTH:
        raise ValueError(f"Source note is longer than {NOTE_MAX_LENGTH} characters")
    return cleaned


def _store_path(path: Path | None = None) -> Path:
    return path or default_source_notes_path()


def load_source_notes(path: Path | None = None) -> list[dict[str, object]]:
    store = _store_path(path)
    if not store.is_file():
        return []
    payload = json.loads(store.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Source notes file must contain a list")
    notes: list[dict[str, object]] = []
    for item in payload:
        if isinstance(item, dict) and item.get("doc_id") and str(item.get("text") or "").strip():
            notes.append(item)
    return notes


def _write_source_notes(notes: list[dict[str, object]], path: Path | None = None) -> None:
    store = _store_path(path)
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps(notes, indent=2) + "\n", encoding="utf-8")


def get_source_note(doc_id: str, path: Path | None = None) -> dict[str, object] | None:
    key = normalize_doc_id(doc_id)
    for item in load_source_notes(path):
        if str(item.get("doc_id")) == key:
            return item
    return None


def save_source_note(
    doc_id: str,
    text: str,
    *,
    title: str = "",
    path: Path | None = None,
) -> dict[str, object]:
    key = normalize_doc_id(doc_id)
    cleaned = normalize_note(text)
    notes = [item for item in load_source_notes(path) if str(item.get("doc_id")) != key]
    record = {
        "doc_id": key,
        "title": str(title or key).strip() or key,
        "text": cleaned,
        "updated_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }
    notes.insert(0, record)
    _write_source_notes(notes, path)
    return record


def delete_source_note(doc_id: str, path: Path | None = None) -> dict[str, object]:
    key = normalize_doc_id(doc_id)
    notes = load_source_notes(path)
    kept = [item for item in notes if str(item.get("doc_id")) != key]
    if len(kept) == len(notes):
        raise FileNotFoundError(f"Source note not found: {key}")
    _write_source_notes(kept, path)
    return {"doc_id": key, "deleted": True}
