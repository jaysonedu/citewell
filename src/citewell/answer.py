"""Extractive answers that always cite retrieved chunks."""

from __future__ import annotations

import re

from citewell.citations import citation_from_hit
from citewell.embeddings import Embedder
from citewell.index import HybridIndex
from citewell.models import Citation, Hit
from citewell.retrieve import search_hybrid
from citewell.tokenize import tokenize

_SENTENCE = re.compile(r"(?<=[.!?])\s+")


class AnswerResult:
    def __init__(
        self,
        question: str,
        answer: str,
        citations: list[Citation],
        hits: list[Hit],
    ) -> None:
        self.question = question
        self.answer = answer
        self.citations = citations
        self.hits = hits

    def to_dict(self) -> dict[str, object]:
        return {
            "question": self.question,
            "answer": self.answer,
            "citations": [citation.model_dump() for citation in self.citations],
            "hits": [
                {
                    "chunk_id": hit.chunk.chunk_id,
                    "doc_id": hit.chunk.doc_id,
                    "title": hit.chunk.title,
                    "score": hit.score,
                    "rank": hit.rank,
                    "source": hit.source,
                    "text": hit.chunk.text,
                }
                for hit in self.hits
            ],
        }


def split_sentences(text: str) -> list[str]:
    parts = [part.strip() for part in _SENTENCE.split(text.strip()) if part.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def _sentence_score(sentence: str, query_terms: set[str]) -> float:
    tokens = set(tokenize(sentence))
    if not tokens or not query_terms:
        return 0.0
    overlap = len(tokens & query_terms)
    return overlap / (len(query_terms) ** 0.5)


def supporting_snippet(chunk_text: str, question: str, max_sentences: int = 2) -> str:
    sentences = split_sentences(chunk_text)
    query_terms = set(tokenize(question))
    ranked = sorted(
        sentences,
        key=lambda sentence: (-_sentence_score(sentence, query_terms), sentence),
    )
    chosen = [sentence for sentence in ranked[:max_sentences] if sentence]
    if not chosen:
        chosen = sentences[:1]
    # Restore original order for readability.
    ordered = [sentence for sentence in sentences if sentence in chosen]
    if ordered and ordered[-1][-1:] not in ".!?":
        ordered = ordered[:-1] or ordered
    return " ".join(ordered) if ordered else chunk_text[:280].strip()


def answer_question(
    index: HybridIndex,
    question: str,
    embedder: Embedder,
    *,
    k: int = 4,
    rerank: bool = False,
) -> AnswerResult:
    question = question.strip()
    if not question:
        raise ValueError("Question is empty")

    hits = search_hybrid(index, question, embedder, k=k, rerank=rerank)
    if not hits:
        return AnswerResult(
            question=question,
            answer=(
                "No supporting passages were retrieved for this question. "
                "Try a more specific wording, or rebuild the index after ingest."
            ),
            citations=[],
            hits=[],
        )

    citations: list[Citation] = []
    quoted: list[str] = []
    for hit in hits:
        snippet = supporting_snippet(hit.chunk.text, question)
        citations.append(citation_from_hit(hit, snippet))
        quoted.append(f"{snippet} [{hit.chunk.title}]")

    lead = (
        "The handbook notes support the following answer. "
        "Each sentence is quoted from a retrieved chunk and cited below."
    )
    body = " ".join(quoted[:3])
    if len(hits) > 0 and not citations:
        raise RuntimeError("Answer generation dropped citations")
    return AnswerResult(
        question=question,
        answer=f"{lead} {body}",
        citations=citations,
        hits=hits,
    )
