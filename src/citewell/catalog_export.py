"""Export the catalog with titles, tags, collections, and hashes."""

from __future__ import annotations

import json
from typing import Any

from citewell.export import normalize_export_format


def export_catalog(catalog: dict[str, Any], fmt: str = "markdown") -> dict[str, str]:
    fmt = normalize_export_format(fmt)
    documents = [item for item in catalog.get("documents") or [] if isinstance(item, dict)]
    payload = {
        "document_count": catalog.get("document_count", len(documents)),
        "corpus_fingerprint": catalog.get("corpus_fingerprint"),
        "stale": catalog.get("stale"),
        "tag": catalog.get("tag"),
        "collection": catalog.get("collection"),
        "documents": [
            {
                "doc_id": item.get("doc_id"),
                "title": item.get("title"),
                "path": item.get("path"),
                "tags": list(item.get("tags") or []),
                "collection": item.get("collection") or "",
                "sha256": item.get("sha256"),
                "words": item.get("words"),
                "chunk_count": item.get("chunk_count"),
            }
            for item in documents
        ],
    }
    if fmt == "json":
        content = json.dumps(payload, indent=2) + "\n"
        filename = "citewell-catalog.json"
    elif fmt == "text":
        content = _text_catalog(payload)
        filename = "citewell-catalog.txt"
    else:
        content = _markdown_catalog(payload)
        filename = "citewell-catalog.md"
    return {"format": fmt, "filename": filename, "content": content}


def _filter_note(payload: dict[str, Any]) -> str:
    parts: list[str] = []
    if payload.get("tag"):
        parts.append(f"tag {payload['tag']}")
    if payload.get("collection"):
        parts.append(f"collection {payload['collection']}")
    return f" ({', '.join(parts)})" if parts else ""


def _markdown_catalog(payload: dict[str, Any]) -> str:
    fingerprint = str(payload.get("corpus_fingerprint") or "")
    lines = [
        "# citewell catalog",
        "",
        f"{payload.get('document_count', 0)} documents{_filter_note(payload)}",
        f"fingerprint `{fingerprint}`",
        "",
    ]
    documents = payload.get("documents") or []
    if not documents:
        lines.append("No documents.")
        lines.append("")
        return "\n".join(lines)
    for item in documents:
        tags = ", ".join(item.get("tags") or []) or "untagged"
        collection = item.get("collection") or "uncollected"
        digest = str(item.get("sha256") or "")
        lines.append(f"## {item.get('title')}")
        lines.append("")
        lines.append(f"- id: `{item.get('doc_id')}`")
        lines.append(f"- tags: {tags}")
        lines.append(f"- collection: {collection}")
        lines.append(f"- sha256: `{digest}`")
        lines.append("")
    return "\n".join(lines)


def _text_catalog(payload: dict[str, Any]) -> str:
    fingerprint = str(payload.get("corpus_fingerprint") or "")
    lines = [
        "citewell catalog",
        f"{payload.get('document_count', 0)} documents{_filter_note(payload)}",
        f"fingerprint {fingerprint}",
        "",
    ]
    documents = payload.get("documents") or []
    if not documents:
        lines.append("No documents.")
        return "\n".join(lines) + "\n"
    for item in documents:
        tags = ",".join(item.get("tags") or []) or "-"
        collection = item.get("collection") or "-"
        lines.append(
            f"{item.get('doc_id')}  {item.get('title')}  "
            f"tags {tags}  collection {collection}  {item.get('sha256')}"
        )
    return "\n".join(lines) + "\n"
