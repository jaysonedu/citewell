"""Build a reading outline for one source note."""

from __future__ import annotations

import re

HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
TITLE_LIMIT = 88


def _clip_title(text: str) -> str:
    compact = " ".join(text.split())
    if len(compact) <= TITLE_LIMIT:
        return compact
    clipped = compact[: TITLE_LIMIT - 1].rsplit(" ", 1)[0]
    return f"{clipped}…"


def _first_sentence(text: str) -> str:
    compact = " ".join(text.split())
    match = re.search(r"[.!?]", compact)
    if match and match.end() >= 12:
        return compact[: match.end()]
    return compact


def _heading_sections(text: str) -> list[dict[str, object]]:
    matches: list[tuple[int, int, str]] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        stripped = line.rstrip("\r\n")
        found = HEADING.match(stripped)
        if found:
            matches.append((offset, len(found.group(1)), found.group(2).strip()))
        offset += len(line)
    if not matches:
        return []
    sections: list[dict[str, object]] = []
    for index, (start, level, title) in enumerate(matches):
        end = matches[index + 1][0] if index + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        sections.append(
            {
                "index": index + 1,
                "level": level,
                "title": title,
                "start": start,
                "end": end,
                "preview": _clip_title(body),
            }
        )
    return sections


def _paragraph_sections(text: str) -> list[dict[str, object]]:
    sections: list[dict[str, object]] = []
    cursor = 0
    for block in PARAGRAPH_SPLIT.split(text):
        if not block.strip():
            cursor = text.find(block, cursor)
            if cursor < 0:
                break
            cursor += len(block)
            continue
        start = text.find(block, cursor)
        if start < 0:
            start = cursor
        end = start + len(block)
        cursor = end
        body = text[start:end]
        sections.append(
            {
                "index": len(sections) + 1,
                "level": 1,
                "title": _clip_title(_first_sentence(body)),
                "start": start,
                "end": end,
                "preview": _clip_title(body),
            }
        )
    return sections


def build_outline(text: str) -> dict[str, object]:
    body = str(text or "")
    heading_sections = _heading_sections(body)
    sections = heading_sections or _paragraph_sections(body)
    return {
        "kind": "headings" if heading_sections else "paragraphs",
        "count": len(sections),
        "sections": sections,
    }
