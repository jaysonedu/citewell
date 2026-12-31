"""FastAPI application and reading-room UI."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from citewell.answer import answer_question
from citewell.corpus import load_corpus
from citewell.embeddings import HASH_ENCODER_NAME, get_embedder, resolve_embedder
from citewell.index import HybridIndex, load_index
from citewell.paths import default_corpus_dir, default_index_dir
from citewell.retrieve import ingest_and_index

WEB_DIR = Path(__file__).resolve().parent / "web"

app = FastAPI(
    title="citewell",
    version="0.1.0",
    description="Hybrid retrieval with citations.",
)

_index: HybridIndex | None = None
_embedder = None


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    k: int = Field(default=4, ge=1, le=12)
    rerank: bool = False


def get_runtime() -> tuple[HybridIndex, object]:
    global _index, _embedder
    if _embedder is None:
        requested = os.environ.get("CITEWELL_EMBEDDER", "auto").strip().lower()
        if requested in {"hash", "hashing"}:
            _embedder = get_embedder("hash")
        elif requested in {"minilm", "dense"}:
            _embedder = get_embedder("minilm")
        else:
            _embedder = resolve_embedder(prefer_minilm=True)
    if _index is None:
        index_dir = default_index_dir()
        try:
            loaded = load_index(index_dir)
            if loaded.encoder_name != _embedder.name:
                raise FileNotFoundError("encoder mismatch")
            _index = loaded
        except (FileNotFoundError, ValueError):
            _index = ingest_and_index(
                default_corpus_dir(),
                index_dir,
                embedder=_embedder,
            )
    return _index, _embedder


@app.get("/health")
def health() -> dict[str, object]:
    try:
        index, embedder = get_runtime()
        return {
            "status": "ok",
            "index_loaded": True,
            "encoder": embedder.name,
            "chunks": len(index.chunks),
        }
    except Exception as exc:
        return {"status": "error", "index_loaded": False, "detail": str(exc)}


@app.get("/docs-index")
def docs_index() -> dict[str, object]:
    documents = load_corpus(default_corpus_dir())
    return {
        "documents": [
            {"doc_id": doc.doc_id, "title": doc.title, "path": Path(doc.path).name}
            for doc in documents
        ]
    }


@app.post("/ask")
def ask(payload: AskRequest) -> dict[str, object]:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is empty")
    try:
        index, embedder = get_runtime()
        result = answer_question(
            index,
            question,
            embedder,
            k=payload.k,
            rerank=payload.rerank,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    body = result.to_dict()
    body["encoder"] = getattr(embedder, "name", HASH_ENCODER_NAME)
    return body


@app.get("/")
def reading_room() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


if WEB_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
