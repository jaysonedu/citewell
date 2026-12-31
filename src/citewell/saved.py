"""Persist named reading-room queries on disk."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from citewell.paths import default_saved_queries_path
from citewell.retrieve import RETRIEVAL_MODES, normalize_mode

MAX_SAVED_QUERIES = 40
QUESTION_MAX_LENGTH = 500


def _store_path(path: Path | None = None) -> Path:
    return path or default_saved_queries_path()


def load_saved_queries(path: Path | None = None) -> list[dict[str, object]]:
    store = _store_path(path)
    if not store.is_file():
        return []
    payload = json.loads(store.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Saved queries file must contain a list")
    queries: list[dict[str, object]] = []
    for item in payload:
        if isinstance(item, dict) and item.get("id") and item.get("question"):
            queries.append(item)
    return queries


def _write_saved_queries(queries: list[dict[str, object]], path: Path | None = None) -> None:
    store = _store_path(path)
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps(queries, indent=2) + "\n", encoding="utf-8")


def save_query(
    question: str,
    *,
    mode: str = "hybrid",
    k: int = 4,
    max_per_doc: int = 2,
    path: Path | None = None,
) -> dict[str, object]:
    cleaned = question.strip()
    if not cleaned:
        raise ValueError("Question is empty")
    if len(cleaned) > QUESTION_MAX_LENGTH:
        raise ValueError(f"Question is longer than {QUESTION_MAX_LENGTH} characters")
    mode = normalize_mode(mode)
    if mode not in RETRIEVAL_MODES:
        raise ValueError(f"Unknown retrieval mode: {mode}")
    if not 1 <= k <= 12:
        raise ValueError("k must be between 1 and 12")
    if not 1 <= max_per_doc <= 12:
        raise ValueError("max_per_doc must be between 1 and 12")

    queries = load_saved_queries(path)
    for item in queries:
        if (
            str(item.get("question")) == cleaned
            and str(item.get("mode")) == mode
            and int(item.get("k") or 0) == k
            and int(item.get("max_per_doc") or 0) == max_per_doc
        ):
            return item
    if len(queries) >= MAX_SAVED_QUERIES:
        raise ValueError(f"At most {MAX_SAVED_QUERIES} queries can be saved")
    record = {
        "id": uuid.uuid4().hex[:12],
        "question": cleaned,
        "mode": mode,
        "k": k,
        "max_per_doc": max_per_doc,
    }
    queries.append(record)
    _write_saved_queries(queries, path)
    return record


def delete_saved_query(query_id: str, path: Path | None = None) -> dict[str, object]:
    queries = load_saved_queries(path)
    kept = [item for item in queries if str(item.get("id")) != query_id]
    if len(kept) == len(queries):
        raise FileNotFoundError(f"Saved query not found: {query_id}")
    _write_saved_queries(kept, path)
    return {"id": query_id, "deleted": True}
