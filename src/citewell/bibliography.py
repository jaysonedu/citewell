"""Build a bibliography of sources cited in the current answer."""

from __future__ import annotations


def _as_citation(item: object) -> dict[str, object] | None:
    if not isinstance(item, dict):
        return None
    doc_id = str(item.get("doc_id") or "").strip()
    if not doc_id:
        return None
    return item


def bibliography_from_answer(payload: dict[str, object]) -> dict[str, object]:
    question = str(payload.get("question") or "").strip()
    abstained = bool(payload.get("abstained"))
    citations = payload.get("citations") or []
    if not isinstance(citations, list):
        citations = []
    entries: list[dict[str, object]] = []
    index: dict[str, dict[str, object]] = {}
    if not abstained:
        for ordinal, raw in enumerate(citations, start=1):
            citation = _as_citation(raw)
            if citation is None:
                continue
            doc_id = str(citation.get("doc_id"))
            entry = index.get(doc_id)
            if entry is None:
                entry = {
                    "index": len(entries) + 1,
                    "doc_id": doc_id,
                    "title": str(citation.get("title") or doc_id),
                    "citation_indexes": [],
                    "chunk_ids": [],
                    "snippets": [],
                }
                index[doc_id] = entry
                entries.append(entry)
            citation_indexes = entry["citation_indexes"]
            chunk_ids = entry["chunk_ids"]
            snippets = entry["snippets"]
            assert isinstance(citation_indexes, list)
            assert isinstance(chunk_ids, list)
            assert isinstance(snippets, list)
            citation_indexes.append(ordinal)
            chunk_id = str(citation.get("chunk_id") or "").strip()
            if chunk_id and chunk_id not in chunk_ids:
                chunk_ids.append(chunk_id)
            snippet = " ".join(str(citation.get("snippet") or "").split())
            if snippet and snippet not in snippets:
                snippets.append(snippet)
    return {
        "question": question,
        "abstained": abstained,
        "count": len(entries),
        "entries": entries,
    }


def format_bibliography(payload: dict[str, object]) -> str:
    bibliography = bibliography_from_answer(payload)
    lines = ["Bibliography"]
    question = str(bibliography.get("question") or "").strip()
    if question:
        lines.append(question)
    entries = bibliography["entries"]
    assert isinstance(entries, list)
    if bibliography.get("abstained") or not entries:
        lines.append("No sources were cited.")
        return "\n".join(lines)
    for entry in entries:
        assert isinstance(entry, dict)
        chunks = ", ".join(str(chunk_id) for chunk_id in entry.get("chunk_ids") or [])
        suffix = f" ({entry['doc_id']})"
        if chunks:
            suffix = f" ({entry['doc_id']}: {chunks})"
        lines.append(f"{entry['index']}. {entry['title']}{suffix}")
    return "\n".join(lines)
