"""Resolve note tags for catalog and retrieval filters."""

from __future__ import annotations

from pathlib import Path

from citewell.corpus import load_corpus, normalize_tag
from citewell.paths import default_corpus_dir


def collect_tags(corpus_dir: Path | None = None) -> list[str]:
    corpus_dir = corpus_dir or default_corpus_dir()
    tags: list[str] = []
    seen: set[str] = set()
    for document in load_corpus(corpus_dir):
        for tag in document.tags:
            if tag not in seen:
                seen.add(tag)
                tags.append(tag)
    return tags


def doc_ids_for_tag(tag: str, corpus_dir: Path | None = None) -> set[str]:
    wanted = normalize_tag(tag)
    corpus_dir = corpus_dir or default_corpus_dir()
    matched = {document.doc_id for document in load_corpus(corpus_dir) if wanted in document.tags}
    if not matched:
        raise ValueError(f"Unknown tag: {wanted}")
    return matched


def resolve_tag_filter(
    tag: str | None,
    corpus_dir: Path | None = None,
) -> tuple[str | None, set[str] | None]:
    if tag is None:
        return None, None
    cleaned = str(tag).strip()
    if not cleaned:
        return None, None
    wanted = normalize_tag(cleaned)
    return wanted, doc_ids_for_tag(wanted, corpus_dir)
