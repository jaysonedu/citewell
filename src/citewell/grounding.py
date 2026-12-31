"""Check that quoted snippets come from retrieved chunks and group sources."""

from __future__ import annotations

import re

from citewell.models import Citation

_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def normalize_ws(text: str) -> str:
    return " ".join(text.split())


def split_quoted_sentences(text: str) -> list[str]:
    parts = [part.strip() for part in _SENTENCE.split(text.strip()) if part.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def snippet_is_grounded(snippet: str, chunk_text: str) -> bool:
    """True when every quoted sentence appears in the source chunk."""
    haystack = normalize_ws(chunk_text)
    sentences = split_quoted_sentences(snippet)
    if not sentences or not haystack:
        return False
    return all(normalize_ws(sentence) in haystack for sentence in sentences)


def unique_passages(citations: list[Citation]) -> list[Citation]:
    """Drop later citations whose quoted snippet was already used."""
    seen: set[str] = set()
    unique: list[Citation] = []
    for citation in citations:
        key = normalize_ws(citation.snippet).lower()
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(citation)
    return unique


def group_sources(citations: list[Citation]) -> list[dict[str, object]]:
    groups: list[dict[str, object]] = []
    index: dict[str, dict[str, object]] = {}
    for ordinal, citation in enumerate(citations, start=1):
        group = index.get(citation.doc_id)
        if group is None:
            group = {
                "doc_id": citation.doc_id,
                "title": citation.title,
                "citation_indexes": [],
                "chunk_ids": [],
            }
            index[citation.doc_id] = group
            groups.append(group)
        indexes = group["citation_indexes"]
        chunk_ids = group["chunk_ids"]
        assert isinstance(indexes, list)
        assert isinstance(chunk_ids, list)
        indexes.append(ordinal)
        if citation.chunk_id not in chunk_ids:
            chunk_ids.append(citation.chunk_id)
    return groups
