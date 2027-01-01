"""Resolve named note collections for catalog and retrieval filters."""

from __future__ import annotations

from pathlib import Path

from citewell.corpus import load_corpus, normalize_collection
from citewell.paths import default_corpus_dir


def collect_collections(corpus_dir: Path | None = None) -> list[str]:
    corpus_dir = corpus_dir or default_corpus_dir()
    names: list[str] = []
    seen: set[str] = set()
    for document in load_corpus(corpus_dir):
        name = document.collection
        if name and name not in seen:
            seen.add(name)
            names.append(name)
    return names


def doc_ids_for_collection(collection: str, corpus_dir: Path | None = None) -> set[str]:
    wanted = normalize_collection(collection)
    corpus_dir = corpus_dir or default_corpus_dir()
    matched = {
        document.doc_id for document in load_corpus(corpus_dir) if document.collection == wanted
    }
    if not matched:
        raise ValueError(f"Unknown collection: {wanted}")
    return matched


def resolve_collection_filter(
    collection: str | None,
    corpus_dir: Path | None = None,
) -> tuple[str | None, set[str] | None]:
    if collection is None:
        return None, None
    cleaned = str(collection).strip()
    if not cleaned:
        return None, None
    wanted = normalize_collection(cleaned)
    return wanted, doc_ids_for_collection(wanted, corpus_dir)


def intersect_doc_ids(*groups: set[str] | None) -> set[str] | None:
    selected = [group for group in groups if group is not None]
    if not selected:
        return None
    allowed = set(selected[0])
    for group in selected[1:]:
        allowed &= group
    return allowed
