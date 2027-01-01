"""Extractive answers that always cite retrieved chunks."""

from __future__ import annotations

import re

from citewell.abstain import ABSTAIN_MESSAGE, content_coverage, should_abstain
from citewell.citations import citation_from_hit
from citewell.cutoff import TermWeights, apply_cutoff, validate_cutoff
from citewell.diversity import DEFAULT_MAX_PER_DOC
from citewell.embeddings import Embedder
from citewell.grounding import group_sources, snippet_is_grounded, unique_passages
from citewell.index import HybridIndex
from citewell.models import Citation, Hit
from citewell.retrieve import hit_debug_dict, normalize_mode, search
from citewell.tokenize import tokenize

_SENTENCE = re.compile(r"(?<=[.!?])\s+")


class AnswerResult:
    def __init__(
        self,
        question: str,
        answer: str,
        citations: list[Citation],
        hits: list[Hit],
        *,
        mode: str = "hybrid",
        k: int = 4,
        encoder: str = "",
        rerank: bool = False,
        max_per_doc: int = DEFAULT_MAX_PER_DOC,
        abstained: bool = False,
        coverage: float = 0.0,
        abstain_reason: str | None = None,
        sources: list[dict[str, object]] | None = None,
        grounded: bool = True,
        cutoff: float = 0.0,
        passage_rerank: bool = False,
        dropped: list[Hit] | None = None,
    ) -> None:
        self.question = question
        self.answer = answer
        self.citations = citations
        self.hits = hits
        self.mode = mode
        self.k = k
        self.encoder = encoder
        self.rerank = rerank
        self.max_per_doc = max_per_doc
        self.abstained = abstained
        self.coverage = coverage
        self.abstain_reason = abstain_reason
        self.sources = sources or []
        self.grounded = grounded
        self.cutoff = cutoff
        self.passage_rerank = passage_rerank
        self.dropped = dropped or []

    def to_dict(self) -> dict[str, object]:
        hit_by_id = {hit.chunk.chunk_id: hit for hit in self.hits}
        citations = []
        for citation in self.citations:
            payload = citation.model_dump()
            hit = hit_by_id.get(citation.chunk_id)
            if hit is not None:
                payload.update(
                    {
                        "score": hit.score,
                        "rank": hit.rank,
                        "source": hit.source,
                        "bm25_rank": hit.bm25_rank,
                        "bm25_score": hit.bm25_score,
                        "dense_rank": hit.dense_rank,
                        "dense_score": hit.dense_score,
                        "rrf_score": hit.rrf_score,
                        "relevance": hit.relevance,
                    }
                )
            citations.append(payload)
        return {
            "question": self.question,
            "answer": self.answer,
            "citations": citations,
            "hits": [hit_debug_dict(hit) for hit in self.hits],
            "retrieval": {
                "mode": self.mode,
                "k": self.k,
                "encoder": self.encoder,
                "rerank": self.rerank,
                "max_per_doc": self.max_per_doc,
                "hits": [hit_debug_dict(hit) for hit in self.hits],
                "cutoff": self.cutoff,
                "passage_rerank": self.passage_rerank,
                "dropped": [hit_debug_dict(hit) for hit in self.dropped],
            },
            "abstained": self.abstained,
            "coverage": self.coverage,
            "abstain_reason": self.abstain_reason,
            "sources": self.sources,
            "grounded": self.grounded,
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
    mode: str = "hybrid",
    rerank: bool = False,
    max_per_doc: int = DEFAULT_MAX_PER_DOC,
    allowed_doc_ids: set[str] | None = None,
    cutoff: float = 0.0,
    passage_rerank: bool = False,
) -> AnswerResult:
    question = question.strip()
    if not question:
        raise ValueError("Question is empty")
    mode = normalize_mode(mode)
    validate_cutoff(cutoff)

    hits = search(
        index,
        question,
        embedder,
        k=k,
        mode=mode,
        rerank=rerank,
        max_per_doc=max_per_doc,
        allowed_doc_ids=allowed_doc_ids,
        passage_rerank=passage_rerank,
    )
    encoder = getattr(embedder, "name", "")
    coverage = content_coverage(question, hits)
    if should_abstain(question, hits):
        reason = "no_hits" if not hits else "low_coverage"
        return AnswerResult(
            question=question,
            answer=ABSTAIN_MESSAGE,
            citations=[],
            hits=hits,
            mode=mode,
            k=k,
            encoder=encoder,
            rerank=rerank,
            max_per_doc=max_per_doc,
            abstained=True,
            coverage=coverage,
            abstain_reason=reason,
            cutoff=cutoff,
            passage_rerank=passage_rerank,
        )

    # Abstention is decided on the full list, so the cutoff only trims answers.
    dropped: list[Hit] = []
    if cutoff > 0.0:
        hits, dropped = apply_cutoff(question, hits, TermWeights(index.chunks), cutoff)

    citations: list[Citation] = []
    hit_text = {hit.chunk.chunk_id: hit.chunk.text for hit in hits}
    for hit in hits:
        snippet = supporting_snippet(hit.chunk.text, question)
        if not snippet_is_grounded(snippet, hit.chunk.text):
            snippet = hit.chunk.text[:280].strip()
        citations.append(citation_from_hit(hit, snippet))

    if not citations:
        raise RuntimeError("Answer generation dropped citations")
    grounded = all(
        snippet_is_grounded(citation.snippet, hit_text[citation.chunk_id])
        for citation in citations
    )
    if not grounded:
        raise RuntimeError("Answer quoted a sentence that is not in the cited chunk")

    passages = unique_passages(citations)
    sources = group_sources(citations)
    titles = [str(source["title"]) for source in sources]
    lead = "Supported by " + "; ".join(titles) + ". Quoted passages:"
    lines = [lead]
    for index, citation in enumerate(passages[:3], start=1):
        lines.append(f"{index}. {citation.snippet}")
    return AnswerResult(
        question=question,
        answer="\n\n".join(lines),
        citations=citations,
        hits=hits,
        mode=mode,
        k=k,
        encoder=encoder,
        rerank=rerank,
        max_per_doc=max_per_doc,
        abstained=False,
        coverage=coverage,
        abstain_reason=None,
        sources=sources,
        grounded=True,
        cutoff=cutoff,
        passage_rerank=passage_rerank,
        dropped=dropped,
    )
