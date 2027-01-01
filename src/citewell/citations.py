"""Citation formatting for CLI and API payloads."""

from __future__ import annotations

from citewell.citation_style import DEFAULT_CITATION_STYLE, normalize_citation_style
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


def _citation_fields(item: Citation | dict[str, object]) -> tuple[str, str, str, str]:
    if isinstance(item, Citation):
        return item.title, item.doc_id, item.chunk_id, item.snippet
    title = str(item.get("title") or item.get("doc_id") or "Untitled")
    doc_id = str(item.get("doc_id") or "")
    chunk_id = str(item.get("chunk_id") or "")
    snippet = str(item.get("snippet") or "")
    return title, doc_id, chunk_id, snippet


def copy_citation_text(
    item: Citation | dict[str, object],
    style: str | None = None,
) -> str:
    """Clipboard text for one citation card."""
    title, doc_id, chunk_id, snippet = _citation_fields(item)
    snippet = snippet.replace("\n", " ").strip()
    if not snippet:
        raise ValueError("Citation snippet is empty")
    chosen = normalize_citation_style(style or DEFAULT_CITATION_STYLE)
    source = f"{doc_id} / {chunk_id}" if chunk_id else doc_id
    if chosen == "apa":
        return f'{title} ({doc_id}). "{snippet}"'
    if chosen == "mla":
        return f'"{snippet}." {title}.'
    if chosen == "chicago":
        return f'"{snippet}." {title} ({source}).'
    return f"{title} ({source})\n\"{snippet}\""


def copy_citations_text(
    citations: list[Citation] | list[dict[str, object]],
    *,
    question: str | None = None,
    style: str | None = None,
) -> str:
    """Clipboard text for the current answer's citations."""
    items = [item for item in citations if item]
    if not items:
        heading = f"{question.strip()}\n\n" if question and question.strip() else ""
        return f"{heading}No citations."
    blocks = [copy_citation_text(item, style=style) for item in items]
    body = "\n\n".join(blocks)
    if question and question.strip():
        return f"{question.strip()}\n\n{body}"
    return body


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
