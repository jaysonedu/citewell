"""FastAPI application and reading-room UI."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from citewell.ablation import run_ablation
from citewell.abstain import MIN_CONTENT_COVERAGE
from citewell.answer import answer_question
from citewell.bibliography import bibliography_from_answer
from citewell.bookmarks import delete_bookmark, load_bookmarks, save_bookmark
from citewell.catalog import build_catalog, document_payload, get_document, index_is_stale
from citewell.catalog_export import export_catalog
from citewell.citation_style import load_citation_style, reset_citation_style, save_citation_style
from citewell.citations import copy_citation_text, copy_citations_text
from citewell.collections import intersect_doc_ids, resolve_collection_filter
from citewell.corpus import load_corpus
from citewell.embeddings import (
    HASH_ENCODER_NAME,
    MINILM_ENCODER_NAME,
    HashingEmbedder,
    MiniLMEmbedder,
    canonical_encoder_name,
    encoders_aligned,
    get_embedder,
    resolve_embedder,
)
from citewell.export import export_answer
from citewell.feedback import get_answer_feedback, load_answer_feedback, save_answer_feedback
from citewell.index import HybridIndex, load_index
from citewell.outline import build_outline
from citewell.passage import locate_passage
from citewell.paths import (
    default_answer_feedback_path,
    default_bookmarks_path,
    default_citation_style_path,
    default_corpus_dir,
    default_index_dir,
    default_recent_questions_path,
    default_saved_queries_path,
    default_session_path,
    default_settings_path,
    default_source_notes_path,
    default_unanswered_path,
)
from citewell.recent import clear_recent_questions, load_recent_questions, record_recent_question
from citewell.related import DEFAULT_LIMIT as RELATED_DEFAULT_LIMIT
from citewell.related import MAX_LIMIT as RELATED_MAX_LIMIT
from citewell.related import related_sources
from citewell.replace import replace_document
from citewell.rerank import rerank_available
from citewell.retrieve import (
    RETRIEVAL_MODES,
    hit_debug_dict,
    ingest_and_index,
    normalize_mode,
    search,
)
from citewell.saved import delete_saved_query, load_saved_queries, save_query
from citewell.session import clear_session, export_session, load_session, record_session_lookup
from citewell.settings import load_settings, save_settings
from citewell.source_notes import (
    delete_source_note,
    get_source_note,
    load_source_notes,
    save_source_note,
)
from citewell.source_search import DEFAULT_LIMIT, MAX_LIMIT, QUERY_MAX_LENGTH, search_source
from citewell.tags import resolve_tag_filter
from citewell.unanswered import (
    clear_unanswered,
    dismiss_unanswered,
    record_outcome,
    summarize_unanswered,
)
from citewell.upload import upload_document

WEB_DIR = Path(__file__).resolve().parent / "web"

app = FastAPI(
    title="citewell",
    version="0.1.0",
    description="Hybrid retrieval with citations.",
)

_index: HybridIndex | None = None
_embedder = None


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    k: int = Field(default=4, ge=1, le=12)
    mode: str = "hybrid"
    rerank: bool = False
    max_per_doc: int = Field(default=2, ge=1, le=12)
    tag: str | None = None
    collection: str | None = None
    cutoff: float = Field(default=0.0, ge=0.0, le=1.0)
    passage_rerank: bool = False


class SettingsRequest(BaseModel):
    k: int = Field(default=4, ge=1, le=12)
    mode: str = "hybrid"
    max_per_doc: int = Field(default=2, ge=1, le=12)
    rerank: bool = False


class UploadRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=80)
    text: str = Field(min_length=1)
    replace: bool = False


class ReplaceRequest(BaseModel):
    text: str = Field(min_length=1)
    filename: str | None = Field(default=None, max_length=80)


class ExportRequest(AskRequest):
    format: str = "markdown"


class SessionExportRequest(BaseModel):
    format: str = "markdown"


class CitationCopyRequest(BaseModel):
    citation: dict[str, object] | None = None
    citations: list[dict[str, object]] | None = None
    question: str | None = Field(default=None, max_length=500)
    style: str | None = None


class CitationStyleRequest(BaseModel):
    style: str = Field(min_length=1, max_length=40)


class SavedQueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    k: int = Field(default=4, ge=1, le=12)
    mode: str = "hybrid"
    max_per_doc: int = Field(default=2, ge=1, le=12)


class BookmarkRequest(BaseModel):
    doc_id: str = Field(min_length=1, max_length=80)
    title: str | None = Field(default=None, max_length=200)
    snippet: str | None = Field(default=None, max_length=2000)
    start: int | None = Field(default=None, ge=0)
    end: int | None = Field(default=None, ge=0)


class AnswerFeedbackRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    helpful: bool


class SourceNoteRequest(BaseModel):
    doc_id: str = Field(min_length=1, max_length=80)
    text: str = Field(min_length=1, max_length=2000)


@app.middleware("http")
async def attach_request_id(request: Request, call_next):
    request_id = request.headers.get("X-Request-Id") or uuid.uuid4().hex
    request.state.request_id = request_id
    response: Response = await call_next(request)
    response.headers["X-Request-Id"] = request_id
    return response


def reset_runtime() -> None:
    global _index, _embedder
    _index = None
    _embedder = None


def _select_embedder(index_encoder: str | None):
    requested = os.environ.get("CITEWELL_EMBEDDER", "auto").strip().lower()
    if requested in {"hash", "hashing"}:
        return get_embedder("hash")
    if requested in {"minilm", "dense"}:
        return get_embedder("minilm")
    canonical_index = canonical_encoder_name(index_encoder) if index_encoder else None
    if canonical_index == HASH_ENCODER_NAME:
        return HashingEmbedder()
    if canonical_index == MINILM_ENCODER_NAME:
        try:
            return MiniLMEmbedder()
        except Exception:
            return HashingEmbedder()
    return resolve_embedder(prefer_minilm=True)


def get_runtime() -> tuple[HybridIndex, object]:
    global _index, _embedder
    if (
        _index is not None
        and _embedder is not None
        and encoders_aligned(_index.encoder_name, getattr(_embedder, "name", None))
    ):
        return _index, _embedder

    reset_runtime()
    index_dir = default_index_dir()
    loaded: HybridIndex | None = None
    try:
        loaded = load_index(index_dir)
    except (FileNotFoundError, ValueError):
        loaded = None

    _embedder = _select_embedder(loaded.encoder_name if loaded is not None else None)
    corpus_dir = default_corpus_dir()
    stale = index_is_stale(
        corpus_dir,
        index_dir,
        chunk_size=loaded.chunk_size if loaded is not None else None,
        chunk_overlap=loaded.chunk_overlap if loaded is not None else None,
    )
    if (
        loaded is not None
        and encoders_aligned(loaded.encoder_name, _embedder.name)
        and not stale
    ):
        _index = loaded
    else:
        _index = ingest_and_index(
            corpus_dir,
            index_dir,
            embedder=_embedder,
        )
    if not encoders_aligned(_index.encoder_name, getattr(_embedder, "name", None)):
        raise RuntimeError(
            f"Index encoder is {_index.encoder_name}, but query encoder is {_embedder.name}"
        )
    return _index, _embedder


@app.get("/live")
def live() -> dict[str, object]:
    return {"status": "live"}


@app.get("/ready")
def ready() -> JSONResponse:
    try:
        index, embedder = get_runtime()
        catalog = build_catalog(default_corpus_dir(), default_index_dir())
        aligned = encoders_aligned(getattr(embedder, "name", None), index.encoder_name)
        stale = bool(catalog["stale"])
        payload = {
            "status": "ready" if aligned and not stale else "not_ready",
            "index_loaded": True,
            "encoder": embedder.name,
            "index_encoder": index.encoder_name,
            "aligned": aligned,
            "stale": stale,
            "chunks": len(index.chunks),
        }
        code = 200 if aligned and not stale else 503
        return JSONResponse(payload, status_code=code)
    except Exception as exc:
        return JSONResponse(
            {"status": "not_ready", "index_loaded": False, "detail": str(exc)},
            status_code=503,
        )


@app.get("/config")
def config() -> dict[str, object]:
    index, embedder = get_runtime()
    return {
        "encoder": embedder.name,
        "index_encoder": index.encoder_name,
        "embedder_env": os.environ.get("CITEWELL_EMBEDDER", "auto"),
        "modes": list(RETRIEVAL_MODES),
        "k": {"default": 4, "min": 1, "max": 12},
        "max_per_doc": {"default": 2, "min": 1, "max": 12},
        "question_max_length": 500,
        "abstain_coverage": MIN_CONTENT_COVERAGE,
        "chunk_size": index.chunk_size,
        "chunk_overlap": index.chunk_overlap,
        "rerank_available": rerank_available(),
    }


@app.get("/health")
def health() -> dict[str, object]:
    try:
        index, embedder = get_runtime()
        catalog = build_catalog(default_corpus_dir(), default_index_dir())
        return {
            "status": "ok",
            "index_loaded": True,
            "encoder": embedder.name,
            "index_encoder": index.encoder_name,
            "aligned": encoders_aligned(embedder.name, index.encoder_name),
            "chunks": len(index.chunks),
            "documents": catalog["document_count"],
            "corpus_fingerprint": catalog["corpus_fingerprint"],
            "stale": False,
            "rerank_available": rerank_available(),
        }
    except Exception as exc:
        return {"status": "error", "index_loaded": False, "detail": str(exc)}


@app.get("/docs-index")
def docs_index() -> dict[str, object]:
    documents = load_corpus(default_corpus_dir())
    return {
        "documents": [
            {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "path": Path(doc.path).name,
                "tags": list(doc.tags),
                "collection": doc.collection,
            }
            for doc in documents
        ]
    }


@app.get("/catalog")
def catalog(
    tag: str | None = Query(default=None),
    collection: str | None = Query(default=None),
) -> dict[str, object]:
    try:
        return build_catalog(
            default_corpus_dir(),
            default_index_dir(),
            tag=tag,
            collection=collection,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/catalog-export")
def catalog_export(
    format: str = Query(default="markdown"),
    tag: str | None = Query(default=None),
    collection: str | None = Query(default=None),
) -> dict[str, object]:
    try:
        catalog = build_catalog(
            default_corpus_dir(),
            default_index_dir(),
            tag=tag,
            collection=collection,
        )
        return export_catalog(catalog, format)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/settings")
def read_settings() -> dict[str, object]:
    try:
        return load_settings(default_settings_path())
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.put("/settings")
def update_settings(payload: SettingsRequest) -> dict[str, object]:
    try:
        return save_settings(payload.model_dump(), default_settings_path())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/saved-queries")
def list_saved_queries() -> dict[str, object]:
    return {"queries": load_saved_queries(default_saved_queries_path())}


@app.post("/saved-queries")
def create_saved_query(payload: SavedQueryRequest) -> dict[str, object]:
    try:
        return save_query(
            payload.question,
            mode=payload.mode,
            k=payload.k,
            max_per_doc=payload.max_per_doc,
            path=default_saved_queries_path(),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/recent-questions")
def list_recent_questions() -> dict[str, object]:
    try:
        questions = load_recent_questions(default_recent_questions_path())
        marks = {
            str(item.get("question") or "").casefold(): item
            for item in load_answer_feedback(default_answer_feedback_path())
        }
        listed = []
        for item in questions:
            record = dict(item)
            mark = marks.get(str(item.get("question") or "").casefold())
            record["feedback"] = mark
            listed.append(record)
        return {"questions": listed}
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.delete("/recent-questions")
def clear_recent() -> dict[str, object]:
    return clear_recent_questions(default_recent_questions_path())


@app.delete("/saved-queries/{query_id}")
def remove_saved_query(query_id: str) -> dict[str, object]:
    try:
        return delete_saved_query(query_id, default_saved_queries_path())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/bookmarks")
def list_bookmarks() -> dict[str, object]:
    try:
        return {"bookmarks": load_bookmarks(default_bookmarks_path())}
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/bookmarks")
def create_bookmark(payload: BookmarkRequest) -> dict[str, object]:
    try:
        document = get_document(payload.doc_id, default_corpus_dir())
        return save_bookmark(
            document.doc_id,
            title=payload.title or document.title,
            snippet=payload.snippet or "",
            start=payload.start,
            end=payload.end,
            path=default_bookmarks_path(),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/bookmarks/{bookmark_id}")
def remove_bookmark(bookmark_id: str) -> dict[str, object]:
    try:
        return delete_bookmark(bookmark_id, default_bookmarks_path())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/documents")
def create_document(payload: UploadRequest) -> dict[str, object]:
    try:
        _index, embedder = get_runtime()
        result = upload_document(
            default_corpus_dir(),
            default_index_dir(),
            filename=payload.filename,
            text=payload.text,
            embedder=embedder,
            replace=payload.replace,
        )
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    reset_runtime()
    return result


@app.put("/documents/{doc_id}")
def update_document(doc_id: str, payload: ReplaceRequest) -> dict[str, object]:
    try:
        _index, embedder = get_runtime()
        result = replace_document(
            default_corpus_dir(),
            default_index_dir(),
            doc_id=doc_id,
            text=payload.text,
            embedder=embedder,
            filename=payload.filename,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    reset_runtime()
    return result


@app.get("/documents/{doc_id}/related")
def related_documents(
    doc_id: str,
    k: int = Query(default=RELATED_DEFAULT_LIMIT, ge=1, le=RELATED_MAX_LIMIT),
    mode: str = Query(default="hybrid"),
) -> dict[str, object]:
    try:
        get_document(doc_id, default_corpus_dir())
        mode = normalize_mode(mode)
        index, embedder = get_runtime()
        result = related_sources(
            index,
            embedder,
            doc_id,
            k=k,
            mode=mode,
            corpus_dir=default_corpus_dir(),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    encoder = getattr(embedder, "name", HASH_ENCODER_NAME)
    result["encoder"] = encoder
    result["index_encoder"] = index.encoder_name
    result["aligned"] = encoders_aligned(encoder, index.encoder_name)
    return result


@app.get("/documents/{doc_id}/outline")
def document_outline(doc_id: str) -> dict[str, object]:
    try:
        document = get_document(doc_id, default_corpus_dir())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    outline = build_outline(document.text)
    return {
        "doc_id": document.doc_id,
        "title": document.title,
        **outline,
    }


@app.get("/documents/{doc_id}/search")
def search_document(
    doc_id: str,
    q: str = Query(min_length=1, max_length=QUERY_MAX_LENGTH),
    limit: int = Query(default=DEFAULT_LIMIT, ge=1, le=MAX_LIMIT),
) -> dict[str, object]:
    try:
        document = get_document(doc_id, default_corpus_dir())
        result = search_source(document.text, q, limit=limit)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "doc_id": document.doc_id,
        "title": document.title,
        **result,
    }


@app.get("/documents/{doc_id}")
def document_preview(
    doc_id: str,
    start: int | None = Query(default=None, ge=0),
    end: int | None = Query(default=None, ge=0),
    snippet: str | None = Query(default=None, max_length=2000),
) -> dict[str, object]:
    try:
        document = get_document(doc_id, default_corpus_dir())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    payload = document_payload(document)
    try:
        payload["source_note"] = get_source_note(document.doc_id, default_source_notes_path())
    except ValueError:
        payload["source_note"] = None
    if snippet or start is not None or end is not None:
        payload["highlight"] = locate_passage(
            document.text,
            snippet=snippet,
            start=start,
            end=end,
        )
    return payload


def _run_search(
    question: str,
    k: int,
    mode: str,
    rerank: bool,
    max_per_doc: int,
    tag: str | None = None,
    collection: str | None = None,
) -> dict[str, object]:
    question = question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is empty")
    try:
        mode = normalize_mode(mode)
        selected_tag, tag_doc_ids = resolve_tag_filter(tag, default_corpus_dir())
        selected_collection, collection_doc_ids = resolve_collection_filter(
            collection, default_corpus_dir()
        )
        allowed_doc_ids = intersect_doc_ids(tag_doc_ids, collection_doc_ids)
        index, embedder = get_runtime()
        hits = search(
            index,
            question,
            embedder,
            k=k,
            mode=mode,
            rerank=rerank,
            max_per_doc=max_per_doc,
            allowed_doc_ids=allowed_doc_ids,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    encoder = getattr(embedder, "name", HASH_ENCODER_NAME)
    index_encoder = index.encoder_name
    return {
        "query": question,
        "mode": mode,
        "k": k,
        "encoder": encoder,
        "index_encoder": index_encoder,
        "aligned": encoders_aligned(encoder, index_encoder),
        "rerank": rerank,
        "max_per_doc": max_per_doc,
        "tag": selected_tag,
        "collection": selected_collection,
        "hits": [hit_debug_dict(hit) for hit in hits],
    }


@app.get("/search")
def search_endpoint(
    q: str = Query(min_length=1, max_length=500),
    k: int = Query(default=5, ge=1, le=12),
    mode: str = Query(default="hybrid"),
    rerank: bool = Query(default=False),
    max_per_doc: int = Query(default=2, ge=1, le=12),
    tag: str | None = Query(default=None),
    collection: str | None = Query(default=None),
) -> dict[str, object]:
    return _run_search(q, k, mode, rerank, max_per_doc, tag, collection)


@app.post("/ask")
def ask(payload: AskRequest) -> dict[str, object]:
    return _ask(payload, log_outcome=True)


def _ask(payload: AskRequest, *, log_outcome: bool = False) -> dict[str, object]:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is empty")
    try:
        mode = normalize_mode(payload.mode)
        selected_tag, tag_doc_ids = resolve_tag_filter(payload.tag, default_corpus_dir())
        selected_collection, collection_doc_ids = resolve_collection_filter(
            payload.collection, default_corpus_dir()
        )
        allowed_doc_ids = intersect_doc_ids(tag_doc_ids, collection_doc_ids)
        index, embedder = get_runtime()
        result = answer_question(
            index,
            question,
            embedder,
            k=payload.k,
            mode=mode,
            rerank=payload.rerank,
            max_per_doc=payload.max_per_doc,
            allowed_doc_ids=allowed_doc_ids,
            cutoff=payload.cutoff,
            passage_rerank=payload.passage_rerank,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    body = result.to_dict()
    body["encoder"] = getattr(embedder, "name", HASH_ENCODER_NAME)
    body["index_encoder"] = index.encoder_name
    body["aligned"] = encoders_aligned(body["encoder"], index.encoder_name)
    body["tag"] = selected_tag
    body["collection"] = selected_collection
    retrieval = body.get("retrieval")
    if isinstance(retrieval, dict):
        retrieval["encoder"] = body["encoder"]
        retrieval["index_encoder"] = body["index_encoder"]
        retrieval["aligned"] = body["aligned"]
    try:
        record_recent_question(
            question,
            mode=mode,
            k=payload.k,
            max_per_doc=payload.max_per_doc,
            tag=selected_tag,
            path=default_recent_questions_path(),
        )
    except ValueError:
        pass
    if log_outcome:
        try:
            record_outcome(
                result, default_unanswered_path(), tag=selected_tag, collection=selected_collection
            )
        except ValueError:
            pass
    body["question"] = question
    body["mode"] = mode
    body["k"] = payload.k
    body["max_per_doc"] = payload.max_per_doc
    try:
        record_session_lookup(body, default_session_path())
    except ValueError:
        pass
    try:
        body["citation_style"] = load_citation_style(default_citation_style_path())["style"]
    except ValueError:
        body["citation_style"] = "card"
    try:
        body["feedback"] = get_answer_feedback(question, default_answer_feedback_path())
    except ValueError:
        body["feedback"] = None
    body["bibliography"] = bibliography_from_answer(body)
    return body


@app.get("/ablation")
def ablation(
    k: int = Query(default=5, ge=1, le=12),
    config: list[str] | None = Query(default=None),  # noqa: B008
) -> dict[str, object]:
    index, embedder = get_runtime()
    try:
        return run_ablation(index, embedder, k=k, configs=config)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Eval questions are not available") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/unanswered")
def list_unanswered() -> dict[str, object]:
    try:
        return summarize_unanswered(default_unanswered_path())
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.delete("/unanswered")
def reset_unanswered() -> dict[str, object]:
    return clear_unanswered(default_unanswered_path())


@app.delete("/unanswered/{question_id}")
def remove_unanswered(question_id: str) -> dict[str, object]:
    try:
        removed = dismiss_unanswered(question_id, default_unanswered_path())
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    if not removed:
        raise HTTPException(status_code=404, detail="Unknown unanswered question")
    return summarize_unanswered(default_unanswered_path())


@app.post("/bibliography")
def answer_bibliography(payload: AskRequest) -> dict[str, object]:
    answer = _ask(payload)
    bibliography = answer.get("bibliography")
    if isinstance(bibliography, dict):
        return bibliography
    return bibliography_from_answer(answer)


@app.get("/source-notes")
def list_source_notes() -> dict[str, object]:
    try:
        return {"notes": load_source_notes(default_source_notes_path())}
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/source-notes/{doc_id}")
def read_source_note(doc_id: str) -> dict[str, object]:
    try:
        get_document(doc_id, default_corpus_dir())
        return {"note": get_source_note(doc_id, default_source_notes_path())}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.put("/source-notes")
def update_source_note(payload: SourceNoteRequest) -> dict[str, object]:
    try:
        document = get_document(payload.doc_id, default_corpus_dir())
        return save_source_note(
            document.doc_id,
            payload.text,
            title=document.title,
            path=default_source_notes_path(),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/source-notes/{doc_id}")
def remove_source_note(doc_id: str) -> dict[str, object]:
    try:
        get_document(doc_id, default_corpus_dir())
        return delete_source_note(doc_id, default_source_notes_path())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/answer-feedback")
def read_answer_feedback(
    question: str | None = Query(default=None, max_length=500),
) -> dict[str, object]:
    try:
        if question is None or not str(question).strip():
            return {"marks": load_answer_feedback(default_answer_feedback_path())}
        return {"feedback": get_answer_feedback(question, default_answer_feedback_path())}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.put("/answer-feedback")
def update_answer_feedback(payload: AnswerFeedbackRequest) -> dict[str, object]:
    try:
        return save_answer_feedback(
            payload.question,
            payload.helpful,
            default_answer_feedback_path(),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/session")
def read_session() -> dict[str, object]:
    try:
        style = load_citation_style(default_citation_style_path())
        return {
            "lookups": load_session(default_session_path()),
            "citation_style": style["style"],
        }
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.delete("/session")
def reset_session() -> dict[str, object]:
    cleared = clear_session(default_session_path())
    reset_citation_style(default_citation_style_path())
    cleared["citation_style"] = "card"
    return cleared


@app.get("/citation-style")
def read_citation_style() -> dict[str, object]:
    try:
        return load_citation_style(default_citation_style_path())
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.put("/citation-style")
def update_citation_style(payload: CitationStyleRequest) -> dict[str, object]:
    try:
        return save_citation_style(payload.style, default_citation_style_path())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/session-export")
def export_reading_session(payload: SessionExportRequest) -> dict[str, object]:
    try:
        return export_session(payload.format, default_session_path())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/citation-copy")
def copy_citations(payload: CitationCopyRequest) -> dict[str, object]:
    try:
        style = payload.style or str(
            load_citation_style(default_citation_style_path())["style"]
        )
        if payload.citation is not None:
            content = copy_citation_text(payload.citation, style=style)
            return {"scope": "citation", "count": 1, "style": style, "content": content}
        citations = payload.citations or []
        content = copy_citations_text(citations, question=payload.question, style=style)
        return {"scope": "answer", "count": len(citations), "style": style, "content": content}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/export")
def export_citations(payload: ExportRequest) -> dict[str, object]:
    answer = _ask(payload)
    try:
        exported = export_answer(answer, payload.format)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    exported["abstained"] = bool(answer.get("abstained"))
    return exported


@app.get("/")
def reading_room() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


if WEB_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
