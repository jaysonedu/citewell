"""Citation style kept for the current reading session."""

from __future__ import annotations

import json
from pathlib import Path

from citewell.paths import default_citation_style_path

CITATION_STYLES = ("card", "apa", "mla", "chicago")
DEFAULT_CITATION_STYLE = "card"


def normalize_citation_style(value: str | None) -> str:
    key = str(value or DEFAULT_CITATION_STYLE).strip().lower()
    if key not in CITATION_STYLES:
        raise ValueError(f"Unknown citation style: {value}")
    return key


def _store_path(path: Path | None = None) -> Path:
    return path or default_citation_style_path()


def load_citation_style(path: Path | None = None) -> dict[str, object]:
    store = _store_path(path)
    if not store.is_file():
        return {"style": DEFAULT_CITATION_STYLE, "styles": list(CITATION_STYLES)}
    payload = json.loads(store.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Citation style file must contain an object")
    style = normalize_citation_style(str(payload.get("style") or DEFAULT_CITATION_STYLE))
    return {"style": style, "styles": list(CITATION_STYLES)}


def save_citation_style(style: str, path: Path | None = None) -> dict[str, object]:
    normalized = normalize_citation_style(style)
    store = _store_path(path)
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps({"style": normalized}, indent=2) + "\n", encoding="utf-8")
    return {"style": normalized, "styles": list(CITATION_STYLES)}


def reset_citation_style(path: Path | None = None) -> dict[str, object]:
    store = _store_path(path)
    if store.is_file():
        store.unlink()
    return {"style": DEFAULT_CITATION_STYLE, "styles": list(CITATION_STYLES)}
