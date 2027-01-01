"""Remember whether an answer was marked helpful."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from citewell.paths import default_answer_feedback_path

QUESTION_MAX_LENGTH = 500


def normalize_question(question: str) -> str:
    cleaned = " ".join(str(question or "").split())
    if not cleaned:
        raise ValueError("Question is empty")
    if len(cleaned) > QUESTION_MAX_LENGTH:
        raise ValueError(f"Question is longer than {QUESTION_MAX_LENGTH} characters")
    return cleaned


def _question_key(question: str) -> str:
    return normalize_question(question).casefold()


def _store_path(path: Path | None = None) -> Path:
    return path or default_answer_feedback_path()


def load_answer_feedback(path: Path | None = None) -> list[dict[str, object]]:
    store = _store_path(path)
    if not store.is_file():
        return []
    payload = json.loads(store.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Answer feedback file must contain a list")
    marks: list[dict[str, object]] = []
    for item in payload:
        if isinstance(item, dict) and item.get("question") and "helpful" in item:
            marks.append(item)
    return marks


def _write_answer_feedback(marks: list[dict[str, object]], path: Path | None = None) -> None:
    store = _store_path(path)
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps(marks, indent=2) + "\n", encoding="utf-8")


def get_answer_feedback(
    question: str,
    path: Path | None = None,
) -> dict[str, object] | None:
    key = _question_key(question)
    for item in load_answer_feedback(path):
        if _question_key(str(item.get("question") or "")) == key:
            return item
    return None


def save_answer_feedback(
    question: str,
    helpful: bool,
    path: Path | None = None,
) -> dict[str, object]:
    if not isinstance(helpful, bool):
        raise ValueError("helpful must be true or false")
    cleaned = normalize_question(question)
    key = cleaned.casefold()
    marks = [
        item
        for item in load_answer_feedback(path)
        if _question_key(str(item.get("question") or "")) != key
    ]
    record = {
        "question": cleaned,
        "helpful": helpful,
        "marked_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }
    marks.insert(0, record)
    _write_answer_feedback(marks, path)
    return record
