"""Find matching passages inside one open source note."""

from __future__ import annotations

QUERY_MAX_LENGTH = 200
DEFAULT_LIMIT = 12
MAX_LIMIT = 24
SNIPPET_RADIUS = 48


def _context_snippet(text: str, start: int, end: int) -> str:
    left = max(0, start - SNIPPET_RADIUS)
    right = min(len(text), end + SNIPPET_RADIUS)
    snippet = " ".join(text[left:right].split())
    if left > 0:
        snippet = f"…{snippet}"
    if right < len(text):
        snippet = f"{snippet}…"
    return snippet


def search_source(
    text: str,
    query: str,
    *,
    limit: int = DEFAULT_LIMIT,
) -> dict[str, object]:
    """Return case-insensitive passages in `text` that contain `query`."""
    cleaned = " ".join(str(query or "").split())
    if not cleaned:
        raise ValueError("Search query is empty")
    if len(cleaned) > QUERY_MAX_LENGTH:
        raise ValueError(f"Search query is longer than {QUERY_MAX_LENGTH} characters")
    if not 1 <= int(limit) <= MAX_LIMIT:
        raise ValueError(f"limit must be between 1 and {MAX_LIMIT}")

    haystack = text.lower()
    needle = cleaned.lower()
    matches: list[dict[str, object]] = []
    cursor = 0
    while len(matches) < limit:
        found = haystack.find(needle, cursor)
        if found < 0:
            break
        end = found + len(cleaned)
        matches.append(
            {
                "index": len(matches) + 1,
                "start": found,
                "end": end,
                "text": text[found:end],
                "snippet": _context_snippet(text, found, end),
            }
        )
        cursor = end
    return {
        "query": cleaned,
        "limit": int(limit),
        "count": len(matches),
        "matches": matches,
    }
