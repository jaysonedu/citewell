"""Keep retrieval from filling k with overlapping chunks from one note."""

from __future__ import annotations

from citewell.models import Hit
from citewell.tokenize import tokenize

DEFAULT_MAX_PER_DOC = 2
DEFAULT_DUPLICATE_JACCARD = 0.86


def token_jaccard(left: str, right: str) -> float:
    left_terms = set(tokenize(left))
    right_terms = set(tokenize(right))
    if not left_terms or not right_terms:
        return 0.0
    return len(left_terms & right_terms) / len(left_terms | right_terms)


def diversify_hits(
    hits: list[Hit],
    k: int,
    *,
    max_per_doc: int = DEFAULT_MAX_PER_DOC,
    duplicate_jaccard: float = DEFAULT_DUPLICATE_JACCARD,
) -> list[Hit]:
    """Prefer unique documents and skip near-duplicate windows, then backfill."""
    if k < 1:
        raise ValueError("k must be >= 1")
    if max_per_doc < 1:
        raise ValueError("max_per_doc must be >= 1")

    selected: list[Hit] = []
    deferred: list[Hit] = []
    per_doc: dict[str, int] = {}
    for hit in hits:
        if len(selected) >= k:
            break
        doc_id = hit.chunk.doc_id
        duplicate = any(
            kept.chunk.doc_id == doc_id
            and token_jaccard(hit.chunk.text, kept.chunk.text) >= duplicate_jaccard
            for kept in selected
        )
        if per_doc.get(doc_id, 0) >= max_per_doc or duplicate:
            deferred.append(hit)
            continue
        selected.append(hit)
        per_doc[doc_id] = per_doc.get(doc_id, 0) + 1

    if len(selected) < k:
        for hit in deferred:
            if len(selected) >= k:
                break
            selected.append(hit)

    return [hit.model_copy(update={"rank": rank}) for rank, hit in enumerate(selected, start=1)]
