"""Resolve corpus, eval, and index directories from the repo or install layout."""

from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    """Return the project root when running from a source checkout."""
    here = Path(__file__).resolve()
    for candidate in (here.parents[2], Path.cwd()):
        if (candidate / "data" / "corpus").is_dir():
            return candidate
    return Path.cwd()


def default_corpus_dir() -> Path:
    override = os.environ.get("CITEWELL_CORPUS", "").strip()
    if override:
        return Path(override)
    return repo_root() / "data" / "corpus"


def default_eval_path() -> Path:
    return repo_root() / "data" / "eval" / "questions.json"


def default_index_dir() -> Path:
    override = os.environ.get("CITEWELL_INDEX", "").strip()
    if override:
        return Path(override)
    return repo_root() / ".citewell" / "index"


def default_saved_queries_path() -> Path:
    return repo_root() / ".citewell" / "saved-queries.json"


def default_settings_path() -> Path:
    return repo_root() / ".citewell" / "settings.json"


def default_recent_questions_path() -> Path:
    return repo_root() / ".citewell" / "recent-questions.json"


def default_session_path() -> Path:
    return repo_root() / ".citewell" / "session.json"


def default_bookmarks_path() -> Path:
    return repo_root() / ".citewell" / "bookmarks.json"


def default_citation_style_path() -> Path:
    return repo_root() / ".citewell" / "citation-style.json"


def default_answer_feedback_path() -> Path:
    return repo_root() / ".citewell" / "answer-feedback.json"


def default_source_notes_path() -> Path:
    return repo_root() / ".citewell" / "source-notes.json"

def default_unanswered_path() -> Path:
    return repo_root() / ".citewell" / "unanswered.json"
