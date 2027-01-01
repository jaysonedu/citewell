"""Shared data models for documents, chunks, and retrieval hits."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Document(BaseModel):
    """A source note loaded from the corpus."""

    doc_id: str
    title: str
    path: str
    text: str
    tags: list[str] = Field(default_factory=list)
    collection: str = ""


class Chunk(BaseModel):
    """A retrieval window with source metadata."""

    chunk_id: str
    doc_id: str
    title: str
    text: str
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    ordinal: int = Field(ge=0)


class Citation(BaseModel):
    """A quoted source attached to an answer."""

    doc_id: str
    title: str
    chunk_id: str
    snippet: str
    start: int
    end: int


class Hit(BaseModel):
    """A ranked retrieval result with optional per-signal debug scores."""

    chunk: Chunk
    score: float
    rank: int
    source: str
    bm25_rank: int | None = None
    bm25_score: float | None = None
    dense_rank: int | None = None
    dense_score: float | None = None
    rrf_score: float | None = None
    relevance: float | None = None
