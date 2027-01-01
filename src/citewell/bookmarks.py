"""Persist cited passages so they can be reopened later."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from citewell.paths import default_bookmarks_path

MAX_BOOKMARKS = 40
SNIPPET_MAX_LENGTH = 2000


def _store_path(path: Path | None = None) -> Path:
    return path or default_bookmarks_path()


def load_bookmarks(path: Path | None = None) -> list[dict[str, object]]:
    store = _store_path(path)
    if not store.is_file():
        return []
    payload = json.loads(store.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Bookmarks file must contain a list")
    bookmarks: list[dict[str, object]] = []
    for item in payload:
        if isinstance(item, dict) and item.get("id") and item.get("doc_id"):
            bookmarks.append(item)
    return bookmarks


def _write_bookmarks(bookmarks: list[dict[str, object]], path: Path | None = None) -> None:
    store = _store_path(path)
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps(bookmarks, indent=2) + "\n", encoding="utf-8")


def save_bookmark(
    doc_id: str,
    *,
    title: str = "",
    snippet: str = "",
    start: int | None = None,
    end: int | None = None,
    path: Path | None = None,
) -> dict[str, object]:
    cleaned_id = str(doc_id or "").strip()
    if not cleaned_id:
        raise ValueError("Document id is empty")
    cleaned_snippet = " ".join(str(snippet or "").split())
    if len(cleaned_snippet) > SNIPPET_MAX_LENGTH:
        raise ValueError(f"Snippet is longer than {SNIPPET_MAX_LENGTH} characters")
    if start is not None and (not isinstance(start, int) or start < 0):
        raise ValueError("start must be a non-negative integer")
    if end is not None and (not isinstance(end, int) or end < 0):
        raise ValueError("end must be a non-negative integer")
    if start is not None and end is not None and end <= start:
        raise ValueError("end must be greater than start")
    if not cleaned_snippet and (start is None or end is None):
        raise ValueError("A bookmark needs a snippet or a character span")

    bookmarks = load_bookmarks(path)
    for item in bookmarks:
        same_span = (
            start is not None
            and end is not None
            and item.get("start") == start
            and item.get("end") == end
        )
        same_snippet = cleaned_snippet and str(item.get("snippet") or "") == cleaned_snippet
        if str(item.get("doc_id")) == cleaned_id and (same_span or same_snippet):
            return item
    if len(bookmarks) >= MAX_BOOKMARKS:
        raise ValueError(f"At most {MAX_BOOKMARKS} passages can be bookmarked")
    record = {
        "id": uuid.uuid4().hex[:12],
        "doc_id": cleaned_id,
        "title": str(title or cleaned_id).strip() or cleaned_id,
        "snippet": cleaned_snippet,
        "start": start,
        "end": end,
    }
    bookmarks.append(record)
    _write_bookmarks(bookmarks, path)
    return record


def delete_bookmark(bookmark_id: str, path: Path | None = None) -> dict[str, object]:
    bookmarks = load_bookmarks(path)
    kept = [item for item in bookmarks if str(item.get("id")) != bookmark_id]
    if len(kept) == len(bookmarks):
        raise FileNotFoundError(f"Bookmark not found: {bookmark_id}")
    _write_bookmarks(kept, path)
    return {"id": bookmark_id, "deleted": True}
