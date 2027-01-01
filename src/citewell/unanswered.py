"""Keep a log of questions citewell abstained on, to show gaps in the corpus."""

from __future__ import annotations

import json
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from citewell.abstain import content_terms
from citewell.answer import AnswerResult
from citewell.paths import default_unanswered_path
from citewell.tokenize import tokenize

MAX_UNANSWERED = 100
MAX_GAP_TERMS = 8


def _key(question: str) -> str:
    return " ".join(tokenize(question)) or question.strip().casefold()


def load_unanswered(path: Path | None = None) -> list[dict]:
    store = path or default_unanswered_path()
    if not store.is_file():
        return []
    payload = json.loads(store.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Unanswered questions file must contain a list")
    return [item for item in payload if isinstance(item, dict) and item.get("id")]


def _write(items: list[dict], path: Path | None) -> None:
    store = path or default_unanswered_path()
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")


def record_outcome(
    result: AnswerResult,
    path: Path | None = None,
    *,
    tag: str | None = None,
    collection: str | None = None,
) -> dict | None:
    """Log an abstention, or drop a logged question that has now been answered."""
    items = load_unanswered(path)
    key = _key(result.question)
    previous = next((item for item in items if _key(item["question"]) == key), None)
    rest = [item for item in items if item is not previous]
    if not result.abstained:
        if previous is not None:
            _write(rest, path)
        return None
    seen = {token for hit in result.hits for token in tokenize(hit.chunk.text)}
    now = datetime.now(UTC).replace(microsecond=0).isoformat()
    top = result.hits[0].chunk if result.hits else None
    record = {
        "id": previous["id"] if previous else uuid.uuid4().hex[:12],
        "question": result.question,
        "count": int(previous.get("count", 1)) + 1 if previous else 1,
        "reason": result.abstain_reason,
        "coverage": result.coverage,
        "missing_terms": sorted(content_terms(result.question) - seen),
        "closest": {"doc_id": top.doc_id, "title": top.title} if top else None,
        "mode": result.mode,
        "k": result.k,
        "tag": tag,
        "collection": collection,
        "first_asked_at": previous["first_asked_at"] if previous else now,
        "last_asked_at": now,
    }
    _write([record, *rest][:MAX_UNANSWERED], path)
    return record


def summarize_unanswered(path: Path | None = None) -> dict:
    """Most-asked first, with the terms most often missing across questions."""
    items = sorted(load_unanswered(path), key=lambda item: -int(item.get("count", 1)))
    gaps = Counter(term for item in items for term in item.get("missing_terms", []))
    ranked = sorted(gaps.items(), key=lambda pair: (-pair[1], pair[0]))[:MAX_GAP_TERMS]
    return {
        "count": len(items),
        "total_asks": sum(int(item.get("count", 1)) for item in items),
        "gap_terms": [{"term": term, "questions": n} for term, n in ranked],
        "questions": items,
    }


def dismiss_unanswered(question_id: str, path: Path | None = None) -> bool:
    items = load_unanswered(path)
    rest = [item for item in items if item["id"] != question_id]
    if len(rest) == len(items):
        return False
    _write(rest, path)
    return True


def clear_unanswered(path: Path | None = None) -> dict:
    _write([], path)
    return summarize_unanswered(path)


def format_unanswered(summary: dict) -> str:
    if not summary["questions"]:
        return "No unanswered questions."
    lines = [f"{summary['count']} unanswered questions ({summary['total_asks']} asks)"]
    if summary["gap_terms"]:
        gaps = ", ".join(f"{g['term']} ({g['questions']})" for g in summary["gap_terms"])
        lines.append(f"missing terms: {gaps}")
    for item in summary["questions"]:
        lines.append(
            f"{item['id']}  x{item['count']}  coverage={item['coverage']:.3f}  "
            f"{item['reason']}  {item['question']}"
        )
        if item.get("closest"):
            lines.append(f"    closest: {item['closest']['title']} ({item['closest']['doc_id']})")
    return "\n".join(lines)
