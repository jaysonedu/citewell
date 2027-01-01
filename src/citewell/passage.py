"""Locate a supporting passage inside a source note."""

from __future__ import annotations

import re


def _collapsed_spans(text: str) -> tuple[str, list[int]]:
    collapsed: list[str] = []
    offsets: list[int] = []
    pending_space = False
    for index, char in enumerate(text):
        if char.isspace():
            pending_space = bool(collapsed)
            continue
        if pending_space:
            collapsed.append(" ")
            offsets.append(index)
            pending_space = False
        collapsed.append(char)
        offsets.append(index)
    return "".join(collapsed), offsets


def locate_passage(
    text: str,
    *,
    snippet: str | None = None,
    start: int | None = None,
    end: int | None = None,
) -> dict[str, object]:
    cleaned = " ".join(str(snippet or "").split())
    if cleaned:
        index = text.find(cleaned)
        if index < 0:
            index = text.find(str(snippet or "").strip())
        if index >= 0:
            raw = str(snippet or "").strip()
            matched = cleaned if text[index : index + len(cleaned)] == cleaned else raw
            return {
                "start": index,
                "end": index + len(matched),
                "matched": "snippet",
                "text": text[index : index + len(matched)],
            }
        collapsed, offsets = _collapsed_spans(text)
        found = collapsed.find(cleaned)
        if found >= 0 and offsets:
            start_at = offsets[found]
            end_at = offsets[found + len(cleaned) - 1] + 1
            return {
                "start": start_at,
                "end": end_at,
                "matched": "snippet",
                "text": text[start_at:end_at],
            }
        pattern = re.escape(cleaned).replace(r"\ ", r"\s+")
        match = re.search(pattern, text)
        if match:
            return {
                "start": match.start(),
                "end": match.end(),
                "matched": "snippet",
                "text": text[match.start() : match.end()],
            }
    if (
        isinstance(start, int)
        and isinstance(end, int)
        and 0 <= start < end <= len(text)
    ):
        return {
            "start": start,
            "end": end,
            "matched": "span",
            "text": text[start:end],
        }
    return {"start": None, "end": None, "matched": None, "text": None}
