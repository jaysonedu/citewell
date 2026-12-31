"""Abstain when retrieved passages do not cover the question."""

from __future__ import annotations

from citewell.models import Hit
from citewell.tokenize import tokenize

# Content-term coverage below this value is treated as unsupported.
# Measured on the hashing index: handbook questions stay well above 0.34,
# while off-topic questions fall to 0.00-0.25 after stopwords are removed.
MIN_CONTENT_COVERAGE = 0.34

STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "what",
        "when",
        "why",
        "how",
        "does",
        "did",
        "are",
        "was",
        "were",
        "is",
        "in",
        "on",
        "of",
        "to",
        "an",
        "or",
        "as",
        "by",
        "at",
        "be",
        "it",
        "its",
        "do",
        "we",
        "you",
        "our",
        "can",
        "should",
        "would",
        "could",
        "if",
        "than",
        "then",
        "into",
        "about",
        "over",
        "after",
        "before",
        "which",
        "who",
        "whom",
        "whose",
        "where",
        "there",
        "their",
        "they",
        "them",
        "have",
        "has",
        "had",
        "not",
        "but",
        "also",
        "any",
        "all",
        "each",
        "every",
        "more",
        "most",
        "some",
        "such",
        "only",
        "same",
        "via",
        "per",
        "use",
        "used",
        "using",
        "make",
        "made",
        "need",
        "needs",
        "still",
        "just",
    }
)

ABSTAIN_MESSAGE = (
    "The handbook does not contain enough supporting evidence for this question. "
    "citewell abstains instead of quoting unrelated passages."
)


def content_terms(question: str) -> set[str]:
    tokens = tokenize(question)
    terms = {token for token in tokens if token not in STOPWORDS}
    return terms or set(tokens)


def content_coverage(question: str, hits: list[Hit]) -> float:
    terms = content_terms(question)
    if not terms or not hits:
        return 0.0
    retrieved: set[str] = set()
    for hit in hits:
        retrieved.update(tokenize(hit.chunk.text))
    return len(terms & retrieved) / len(terms)


def should_abstain(question: str, hits: list[Hit]) -> bool:
    if not hits:
        return True
    return content_coverage(question, hits) < MIN_CONTENT_COVERAGE
