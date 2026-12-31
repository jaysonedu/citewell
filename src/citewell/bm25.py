"""Okapi BM25 over chunk text."""

from __future__ import annotations

import math
from collections import Counter

from citewell.models import Chunk
from citewell.tokenize import tokenize


class BM25Index:
    """Sparse inverted ranking with BM25 term weighting."""

    def __init__(
        self,
        chunks: list[Chunk],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if not chunks:
            raise ValueError("BM25 index requires at least one chunk")
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(chunk.text) for chunk in chunks]
        self.doc_len = [len(tokens) for tokens in self.doc_tokens]
        self.avgdl = sum(self.doc_len) / len(self.doc_len)
        self.tf = [Counter(tokens) for tokens in self.doc_tokens]
        df: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            df.update(set(tokens))
        self.df = df
        self.n = len(chunks)

    def idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        values = [0.0] * self.n
        if not terms:
            return values
        for i, freqs in enumerate(self.tf):
            score = 0.0
            dl = self.doc_len[i] or 1
            for term in terms:
                freq = freqs.get(term, 0)
                if freq == 0:
                    continue
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                score += self.idf(term) * (freq * (self.k1 + 1.0)) / denom
            values[i] = score
        return values

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        ranked = sorted(
            enumerate(self.scores(query)),
            key=lambda item: (-item[1], self.chunks[item[0]].chunk_id),
        )
        return [(idx, score) for idx, score in ranked[:k] if score > 0.0]
