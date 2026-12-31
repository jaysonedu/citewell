"""Plain tokenization shared by BM25 and the hashing embedder."""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase, keep alphanumeric tokens of length >= 2."""
    return [token for token in _TOKEN.findall(text.lower()) if len(token) >= 2]
