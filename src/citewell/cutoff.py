"""Drop retrieved passages that score well below the best one for a question."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable

from citewell.abstain import STOPWORDS
from citewell.models import Chunk, Hit
from citewell.tokenize import tokenize

# Chosen on the hashing index with the bundled eval set. See `citewell eval --cutoff`.
DEFAULT_CUTOFF = 0.65

BM25_WEIGHT = 0.40
DENSE_WEIGHT = 0.30
COVERAGE_WEIGHT = 0.15
TITLE_WEIGHT = 0.15


def stem(token: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def stemmed_terms(text: str) -> list[str]:
    return [stem(token) for token in tokenize(text) if token not in STOPWORDS]


class TermWeights:
    """IDF weights over stemmed content terms, computed from the indexed chunks."""

    def __init__(self, chunks: Iterable[Chunk]) -> None:
        self.df: Counter[str] = Counter()
        self.n = 0
        for chunk in chunks:
            self.df.update(set(stemmed_terms(chunk.text)))
            self.n += 1

    def idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))

    def coverage(self, query_terms: set[str], terms: set[str]) -> float:
        """Share of the question's IDF mass, over known terms, present in `terms`."""
        known = sorted(term for term in query_terms if self.df.get(term))
        total = sum(self.idf(term) for term in known)
        if total <= 0.0:
            return 0.0
        return sum(self.idf(term) for term in known if term in terms) / total


def validate_cutoff(cutoff: float) -> float:
    if not 0.0 <= cutoff <= 1.0:
        raise ValueError("cutoff must be between 0 and 1")
    return cutoff


def _relative(values: list[float]) -> list[float]:
    clipped = [max(value, 0.0) for value in values]
    top = max(clipped, default=0.0)
    return [value / top if top > 0.0 else 0.0 for value in clipped]


def relevance_scores(question: str, hits: list[Hit], weights: TermWeights) -> list[float]:
    """Relevance of each hit as a fraction of the strongest hit in the list."""
    query_terms = set(stemmed_terms(question))
    bm25 = _relative([hit.bm25_score or 0.0 for hit in hits])
    dense = _relative([hit.dense_score or 0.0 for hit in hits])
    raw = [
        BM25_WEIGHT * b
        + DENSE_WEIGHT * d
        + COVERAGE_WEIGHT * weights.coverage(query_terms, set(stemmed_terms(hit.chunk.text)))
        + TITLE_WEIGHT * weights.coverage(query_terms, set(stemmed_terms(hit.chunk.title)))
        for hit, b, d in zip(hits, bm25, dense, strict=True)
    ]
    return _relative(raw)


def apply_cutoff(
    question: str,
    hits: list[Hit],
    weights: TermWeights,
    cutoff: float,
) -> tuple[list[Hit], list[Hit]]:
    """Split hits into kept and dropped. The top-ranked hit is always kept."""
    validate_cutoff(cutoff)
    kept: list[Hit] = []
    dropped: list[Hit] = []
    for position, (hit, score) in enumerate(
        zip(hits, relevance_scores(question, hits, weights), strict=True)
    ):
        scored = hit.model_copy(update={"relevance": score})
        if cutoff == 0.0 or position == 0 or score >= cutoff:
            kept.append(scored.model_copy(update={"rank": len(kept) + 1}))
        else:
            dropped.append(scored)
    return kept, dropped
