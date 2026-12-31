"""Export an answered question and its citations."""

from __future__ import annotations

import json
from typing import Any

EXPORT_FORMATS = ("markdown", "json", "text")


def normalize_export_format(value: str) -> str:
    key = value.strip().lower()
    if key not in EXPORT_FORMATS:
        raise ValueError(f"Unknown export format: {value}")
    return key


def export_answer(payload: dict[str, Any], fmt: str = "markdown") -> dict[str, str]:
    fmt = normalize_export_format(fmt)
    if fmt == "json":
        content = json.dumps(payload, indent=2) + "\n"
        filename = "citewell-citations.json"
    elif fmt == "text":
        content = _text_export(payload)
        filename = "citewell-citations.txt"
    else:
        content = _markdown_export(payload)
        filename = "citewell-citations.md"
    return {"format": fmt, "filename": filename, "content": content}


def _citations(payload: dict[str, Any]) -> list[dict[str, Any]]:
    citations = payload.get("citations") or []
    return [item for item in citations if isinstance(item, dict)]


def _markdown_export(payload: dict[str, Any]) -> str:
    lines = [
        f"# {payload.get('question') or 'citewell lookup'}",
        "",
        str(payload.get("answer") or "").strip(),
        "",
        "## Citations",
        "",
    ]
    citations = _citations(payload)
    if payload.get("abstained") or not citations:
        lines.append("No citations. The reading room abstained or found no support.")
        lines.append("")
        return "\n".join(lines)
    for index, citation in enumerate(citations, start=1):
        snippet = str(citation.get("snippet") or "").replace("\n", " ").strip()
        lines.append(
            f"{index}. **{citation.get('title')}** "
            f"(`{citation.get('doc_id')}` / `{citation.get('chunk_id')}`)"
        )
        lines.append(f"   > {snippet}")
        lines.append("")
    return "\n".join(lines)


def _text_export(payload: dict[str, Any]) -> str:
    lines = [
        str(payload.get("question") or "citewell lookup"),
        "",
        str(payload.get("answer") or "").strip(),
        "",
        "Citations",
    ]
    citations = _citations(payload)
    if payload.get("abstained") or not citations:
        lines.append("No citations.")
        return "\n".join(lines) + "\n"
    for index, citation in enumerate(citations, start=1):
        snippet = str(citation.get("snippet") or "").replace("\n", " ").strip()
        lines.append(
            f"[{index}] {citation.get('title')} "
            f"({citation.get('doc_id')} / {citation.get('chunk_id')})"
        )
        lines.append(f'    "{snippet}"')
    return "\n".join(lines) + "\n"
