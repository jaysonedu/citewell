"""Citation formatting for CLI and API payloads."""

from __future__ import annotations

from citewell.models import Citation, Hit


def format_citation(citation: Citation, index: int) -> str:
    snippet = citation.snippet.replace("\n", " ").strip()
    return (
        f"[{index}] {citation.title} ({citation.doc_id} / {citation.chunk_id})\n"
        f'    "{snippet}"'
    )


def format_citations(citations: list[Citation]) -> str:
    if not citations:
        return "No citations."
    return "\n".join(format_citation(citation, i) for i, citation in enumerate(citations, start=1))


def citation_from_hit(hit: Hit, snippet: str) -> Citation:
    chunk = hit.chunk
    return Citation(
        doc_id=chunk.doc_id,
        title=chunk.title,
        chunk_id=chunk.chunk_id,
        snippet=snippet.strip(),
        start=chunk.start,
        end=chunk.end,
    )
