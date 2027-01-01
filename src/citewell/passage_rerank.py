"""Offline passage reranker that rescores candidates without a model download."""

from __future__ import annotations

from citewell.cutoff import TermWeights, stemmed_terms
from citewell.grounding import split_quoted_sentences
from citewell.models import Chunk, Hit

RERANK_POOL = 12

WEIGHTS = {
    "prior": 0.25,
    "coverage": 0.25,
    "window": 0.25,
    "title": 0.15,
    "document": 0.10,
}


def _best_window(query_terms: set[str], text: str, weights: TermWeights) -> float:
    """Best coverage inside two adjacent sentences, which rewards nearby matches."""
    sentences = [set(stemmed_terms(s)) for s in split_quoted_sentences(text)]
    if len(sentences) < 2:
        return weights.coverage(query_terms, set().union(*sentences))
    return max(
        weights.coverage(query_terms, left | right)
        for left, right in zip(sentences, sentences[1:], strict=False)
    )


def passage_features(
    question: str, hits: list[Hit], corpus: list[Chunk]
) -> list[dict[str, float]]:
    weights = TermWeights(corpus)
    query_terms = set(stemmed_terms(question))
    documents: dict[str, set[str]] = {}
    for chunk in corpus:
        documents.setdefault(chunk.doc_id, set()).update(stemmed_terms(chunk.text))
    features = []
    for position, hit in enumerate(hits):
        chunk = hit.chunk
        features.append(
            {
                "prior": 1.0 - position / max(len(hits), 1),
                "coverage": weights.coverage(query_terms, set(stemmed_terms(chunk.text))),
                "window": _best_window(query_terms, chunk.text, weights),
                "title": weights.coverage(query_terms, set(stemmed_terms(chunk.title))),
                "document": weights.coverage(query_terms, documents.get(chunk.doc_id, set())),
            }
        )
    return features


def rerank_passages(question: str, hits: list[Hit], corpus: list[Chunk]) -> list[Hit]:
    """Reorder the leading candidates by a linear mix of passage features."""
    head, tail = hits[:RERANK_POOL], hits[RERANK_POOL:]
    scored = []
    for hit, features in zip(head, passage_features(question, head, corpus), strict=True):
        score = sum(WEIGHTS[name] * value for name, value in features.items())
        scored.append(hit.model_copy(update={"score": score, "source": f"{hit.source}+passage"}))
    scored.sort(key=lambda hit: -hit.score)
    return scored + tail
