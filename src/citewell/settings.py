"""Reading-room defaults stored on disk."""

from __future__ import annotations

import json
from pathlib import Path

from citewell.paths import default_settings_path
from citewell.retrieve import normalize_mode

DEFAULT_SETTINGS = {
    "k": 4,
    "mode": "hybrid",
    "max_per_doc": 2,
    "rerank": False,
}


def _store_path(path: Path | None = None) -> Path:
    return path or default_settings_path()


def normalize_settings(payload: dict[str, object] | None = None) -> dict[str, object]:
    raw = dict(DEFAULT_SETTINGS)
    if payload:
        raw.update(payload)
    try:
        k = int(raw["k"])
        max_per_doc = int(raw["max_per_doc"])
    except (TypeError, ValueError) as exc:
        raise ValueError("k and max_per_doc must be integers") from exc
    if not 1 <= k <= 12:
        raise ValueError("k must be between 1 and 12")
    if not 1 <= max_per_doc <= 12:
        raise ValueError("max_per_doc must be between 1 and 12")
    mode = normalize_mode(str(raw["mode"]))
    rerank = raw["rerank"]
    if not isinstance(rerank, bool):
        raise ValueError("rerank must be true or false")
    return {"k": k, "mode": mode, "max_per_doc": max_per_doc, "rerank": rerank}


def load_settings(path: Path | None = None) -> dict[str, object]:
    store = _store_path(path)
    if not store.is_file():
        return dict(DEFAULT_SETTINGS)
    payload = json.loads(store.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Settings file must contain an object")
    return normalize_settings(payload)


def save_settings(payload: dict[str, object], path: Path | None = None) -> dict[str, object]:
    settings = normalize_settings(payload)
    store = _store_path(path)
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    return settings
