"""Persist the current reading session and export it."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from citewell.export import normalize_export_format
from citewell.paths import default_session_path

MAX_SESSION_LOOKUPS = 20


def _store_path(path: Path | None = None) -> Path:
    return path or default_session_path()


def load_session(path: Path | None = None) -> list[dict[str, object]]:
    store = _store_path(path)
    if not store.is_file():
        return []
    payload = json.loads(store.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Session file must contain a list")
    lookups: list[dict[str, object]] = []
    for item in payload:
        if isinstance(item, dict) and item.get("id") and item.get("question"):
            lookups.append(item)
    return lookups


def _write_session(lookups: list[dict[str, object]], path: Path | None = None) -> None:
    store = _store_path(path)
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps(lookups, indent=2) + "\n", encoding="utf-8")


def _compact_citations(payload: dict[str, Any]) -> list[dict[str, object]]:
    citations = payload.get("citations") or []
    compact: list[dict[str, object]] = []
    for item in citations:
        if not isinstance(item, dict):
            continue
        compact.append(
            {
                "doc_id": item.get("doc_id"),
                "title": item.get("title"),
                "chunk_id": item.get("chunk_id"),
                "snippet": item.get("snippet"),
                "start": item.get("start"),
                "end": item.get("end"),
            }
        )
    return compact


def record_session_lookup(
    payload: dict[str, Any],
    path: Path | None = None,
) -> dict[str, object]:
    question = str(payload.get("question") or "").strip()
    if not question:
        raise ValueError("Question is empty")
    record = {
        "id": uuid.uuid4().hex[:12],
        "asked_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "question": question,
        "mode": payload.get("mode") or (payload.get("retrieval") or {}).get("mode") or "hybrid",
        "k": payload.get("k") or (payload.get("retrieval") or {}).get("k") or 4,
        "max_per_doc": payload.get("max_per_doc")
        or (payload.get("retrieval") or {}).get("max_per_doc")
        or 2,
        "tag": payload.get("tag"),
        "abstained": bool(payload.get("abstained")),
        "answer": payload.get("answer") or "",
        "citations": _compact_citations(payload),
    }
    lookups = load_session(path)
    lookups.append(record)
    _write_session(lookups[-MAX_SESSION_LOOKUPS:], path)
    return record


def clear_session(path: Path | None = None) -> dict[str, object]:
    _write_session([], path)
    return {"cleared": True, "lookups": []}


def export_session(fmt: str = "markdown", path: Path | None = None) -> dict[str, str]:
    fmt = normalize_export_format(fmt)
    lookups = load_session(path)
    if fmt == "json":
        content = json.dumps({"lookups": lookups}, indent=2) + "\n"
        filename = "citewell-session.json"
    elif fmt == "text":
        content = _text_session(lookups)
        filename = "citewell-session.txt"
    else:
        content = _markdown_session(lookups)
        filename = "citewell-session.md"
    return {"format": fmt, "filename": filename, "content": content}


def _markdown_session(lookups: list[dict[str, object]]) -> str:
    lines = ["# citewell reading session", ""]
    if not lookups:
        lines.append("No lookups in this reading session.")
        lines.append("")
        return "\n".join(lines)
    for index, item in enumerate(lookups, start=1):
        lines.append(f"## {index}. {item.get('question')}")
        lines.append("")
        lines.append(str(item.get("answer") or "").strip())
        lines.append("")
        citations = item.get("citations") or []
        if item.get("abstained") or not citations:
            lines.append("No citations.")
            lines.append("")
            continue
        lines.append("Citations:")
        lines.append("")
        for cite_index, citation in enumerate(citations, start=1):
            if not isinstance(citation, dict):
                continue
            snippet = str(citation.get("snippet") or "").replace("\n", " ").strip()
            lines.append(
                f"{cite_index}. **{citation.get('title')}** "
                f"(`{citation.get('doc_id')}` / `{citation.get('chunk_id')}`)"
            )
            lines.append(f"   > {snippet}")
            lines.append("")
    return "\n".join(lines)


def _text_session(lookups: list[dict[str, object]]) -> str:
    lines = ["citewell reading session", ""]
    if not lookups:
        lines.append("No lookups in this reading session.")
        return "\n".join(lines) + "\n"
    for index, item in enumerate(lookups, start=1):
        lines.append(f"{index}. {item.get('question')}")
        lines.append(str(item.get("answer") or "").strip())
        citations = item.get("citations") or []
        if item.get("abstained") or not citations:
            lines.append("No citations.")
        else:
            for citation in citations:
                if isinstance(citation, dict):
                    snippet = str(citation.get("snippet") or "").replace("\n", " ").strip()
                    lines.append(f"- {citation.get('title')}: {snippet}")
        lines.append("")
    return "\n".join(lines)
