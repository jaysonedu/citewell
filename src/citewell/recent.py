"""Keep a short history of recent asks, separate from saved queries."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

from citewell.paths import default_recent_questions_path
from citewell.retrieve import RETRIEVAL_MODES, normalize_mode

MAX_RECENT_QUESTIONS = 12
QUESTION_MAX_LENGTH = 500


def _store_path(path: Path | None = None) -> Path:
    return path or default_recent_questions_path()


def load_recent_questions(path: Path | None = None) -> list[dict[str, object]]:
    store = _store_path(path)
    if not store.is_file():
        return []
    payload = json.loads(store.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Recent questions file must contain a list")
    questions: list[dict[str, object]] = []
    for item in payload:
        if isinstance(item, dict) and item.get("id") and item.get("question"):
            questions.append(item)
    return questions


def _write_recent_questions(
    questions: list[dict[str, object]],
    path: Path | None = None,
) -> None:
    store = _store_path(path)
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps(questions, indent=2) + "\n", encoding="utf-8")


def record_recent_question(
    question: str,
    *,
    mode: str = "hybrid",
    k: int = 4,
    max_per_doc: int = 2,
    tag: str | None = None,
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
    cleaned_tag = str(tag).strip().lower() if tag else None

    questions = [
        item
        for item in load_recent_questions(path)
        if str(item.get("question")) != cleaned
    ]
    record = {
        "id": uuid.uuid4().hex[:12],
        "question": cleaned,
        "mode": mode,
        "k": k,
        "max_per_doc": max_per_doc,
        "tag": cleaned_tag,
        "asked_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }
    questions.insert(0, record)
    _write_recent_questions(questions[:MAX_RECENT_QUESTIONS], path)
    return record


def clear_recent_questions(path: Path | None = None) -> dict[str, object]:
    _write_recent_questions([], path)
    return {"cleared": True, "questions": []}
