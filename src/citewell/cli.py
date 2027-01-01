"""Command line: ingest, catalog, ask, eval, status, serve."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from citewell.ablation import CONFIGS, format_ablation, run_ablation
from citewell.answer import answer_question
from citewell.bibliography import bibliography_from_answer, format_bibliography
from citewell.bookmarks import delete_bookmark, load_bookmarks, save_bookmark
from citewell.catalog import (
    build_catalog,
    document_payload,
    get_document,
    index_is_stale,
    validate_corpus,
)
from citewell.catalog_export import export_catalog
from citewell.citation_style import load_citation_style, save_citation_style
from citewell.citations import copy_citation_text, copy_citations_text, format_citations
from citewell.collections import intersect_doc_ids, resolve_collection_filter
from citewell.cutoff import DEFAULT_CUTOFF
from citewell.embeddings import (
    HASH_ENCODER_NAME,
    encoders_aligned,
    get_embedder,
    resolve_embedder,
)
from citewell.evaluate import (
    AbstainRow,
    MetricRow,
    build_eval_report,
    evaluate_cutoff,
    evaluate_passage_rerank,
    format_cutoff_table,
    format_eval_table,
    format_rerank_table,
    load_questions,
    write_eval_report,
)
from citewell.export import export_answer
from citewell.feedback import get_answer_feedback, load_answer_feedback, save_answer_feedback
from citewell.index import load_index
from citewell.models import Hit
from citewell.outline import build_outline
from citewell.paths import (
    default_answer_feedback_path,
    default_bookmarks_path,
    default_citation_style_path,
    default_corpus_dir,
    default_eval_path,
    default_index_dir,
    default_recent_questions_path,
    default_saved_queries_path,
    default_session_path,
    default_settings_path,
    default_source_notes_path,
    default_unanswered_path,
)
from citewell.recent import clear_recent_questions, load_recent_questions, record_recent_question
from citewell.related import related_sources
from citewell.replace import replace_document
from citewell.retrieve import ingest_and_index
from citewell.saved import delete_saved_query, load_saved_queries, save_query
from citewell.session import clear_session, export_session, load_session, record_session_lookup
from citewell.settings import load_settings, save_settings
from citewell.source_notes import (
    delete_source_note,
    get_source_note,
    load_source_notes,
    save_source_note,
)
from citewell.source_search import search_source
from citewell.tags import resolve_tag_filter
from citewell.unanswered import (
    clear_unanswered,
    dismiss_unanswered,
    format_unanswered,
    record_outcome,
    summarize_unanswered,
)
from citewell.upload import upload_document


def _add_shared(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--index", type=Path, default=default_index_dir())
    parser.add_argument(
        "--embedder",
        choices=["auto", "hash", "minilm"],
        default="auto",
        help="auto uses MiniLM when installed, otherwise the hashing embedder",
    )


def _add_answer_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cutoff",
        type=float,
        nargs="?",
        const=DEFAULT_CUTOFF,
        default=0.0,
        help=f"Drop passages below this share of the best score (default {DEFAULT_CUTOFF})",
    )
    parser.add_argument(
        "--passage-rerank",
        action="store_true",
        help="Rescore candidates with the offline passage reranker",
    )


def _answer_options(args: argparse.Namespace) -> dict[str, object]:
    return {"cutoff": args.cutoff, "passage_rerank": args.passage_rerank}


def _resolve(name: str):
    if name == "auto":
        embedder = resolve_embedder(prefer_minilm=True)
        if embedder.name == HASH_ENCODER_NAME:
            print(
                "MiniLM is unavailable; using the hashing embedder. "
                'Install ".[ml]" for dense MiniLM vectors.',
                file=sys.stderr,
            )
        return embedder
    return get_embedder(name)


def cmd_ingest(args: argparse.Namespace) -> int:
    embedder = _resolve(args.embedder)
    index = ingest_and_index(
        args.corpus,
        args.index,
        embedder=embedder,
        size=args.size,
        overlap=args.overlap,
    )
    print(
        f"Indexed {len(index.chunks)} chunks from {args.corpus} "
        f"with encoder {index.encoder_name}."
    )
    return 0


def _format_score(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _format_rank(value: int | None) -> str:
    return "n/a" if value is None else str(value)


def format_retrieval_debug(
    hits: list[Hit],
    *,
    mode: str,
    k: int,
    encoder: str,
    max_per_doc: int | None = None,
) -> str:
    lines = [
        "Retrieval",
        f"mode: {mode}  k: {k}  encoder: {encoder}"
        + (f"  max_per_doc: {max_per_doc}" if max_per_doc is not None else ""),
    ]
    if not hits:
        lines.append("no hits")
        return "\n".join(lines)
    for hit in hits:
        lines.append(
            f"{hit.rank}. {hit.chunk.chunk_id}  source={hit.source}  "
            f"score={_format_score(hit.score)}  "
            f"bm25=#{_format_rank(hit.bm25_rank)} ({_format_score(hit.bm25_score)})  "
            f"dense=#{_format_rank(hit.dense_rank)} ({_format_score(hit.dense_score)})  "
            f"rrf={_format_score(hit.rrf_score)}"
            + ("" if hit.relevance is None else f"  relevance={hit.relevance:.3f}")
        )
    return "\n".join(lines)


def cmd_ask(args: argparse.Namespace) -> int:
    embedder = _resolve(args.embedder)
    index = load_index(args.index)
    selected_tag, tag_doc_ids = resolve_tag_filter(args.tag, args.corpus)
    selected_collection, collection_doc_ids = resolve_collection_filter(
        args.collection, args.corpus
    )
    allowed_doc_ids = intersect_doc_ids(tag_doc_ids, collection_doc_ids)
    result = answer_question(
        index,
        args.question,
        embedder,
        k=args.k,
        mode=args.mode,
        rerank=args.rerank,
        max_per_doc=args.max_per_doc,
        allowed_doc_ids=allowed_doc_ids,
        **_answer_options(args),
    )
    if selected_tag:
        print(f"tag: {selected_tag}")
    if selected_collection:
        print(f"collection: {selected_collection}")
    record_recent_question(
        args.question,
        mode=args.mode,
        k=args.k,
        max_per_doc=args.max_per_doc,
        tag=selected_tag,
        path=args.recent,
    )
    payload = result.to_dict()
    payload["question"] = args.question
    payload["mode"] = result.mode
    payload["k"] = result.k
    payload["max_per_doc"] = result.max_per_doc
    payload["tag"] = selected_tag
    payload["collection"] = selected_collection
    record_session_lookup(payload, args.session)
    record_outcome(result, args.unanswered, tag=selected_tag, collection=selected_collection)
    if result.abstained:
        print("Abstain")
        print(result.answer)
        print(f"coverage: {result.coverage:.3f}  reason: {result.abstain_reason}")
    else:
        print(result.answer)
        print()
        print("Citations")
        print(format_citations(result.citations))
        if result.sources:
            print()
            print("Sources")
            for source in result.sources:
                chunks = ", ".join(str(chunk_id) for chunk_id in source["chunk_ids"])
                print(f"- {source['title']} ({source['doc_id']}): {chunks}")
    print()
    print(
        format_retrieval_debug(
            result.hits,
            mode=result.mode,
            k=result.k,
            encoder=result.encoder or embedder.name,
            max_per_doc=result.max_per_doc,
        )
    )
    if result.cutoff > 0.0 and not result.abstained:
        print(f"cutoff: {result.cutoff:.2f}  dropped: {len(result.dropped)}")
        for hit in result.dropped:
            print(f"- {hit.chunk.chunk_id}  relevance={hit.relevance:.3f}")
    return 0


def _metric_rows(payload: object) -> list[MetricRow]:
    rows = []
    if not isinstance(payload, list):
        return rows
    for item in payload:
        if isinstance(item, dict):
            rows.append(MetricRow(**item))
    return rows


def cmd_bibliography(args: argparse.Namespace) -> int:
    embedder = _resolve(args.embedder)
    index = load_index(args.index)
    _selected_tag, tag_doc_ids = resolve_tag_filter(args.tag, args.corpus)
    _selected_collection, collection_doc_ids = resolve_collection_filter(
        args.collection, args.corpus
    )
    allowed_doc_ids = intersect_doc_ids(tag_doc_ids, collection_doc_ids)
    result = answer_question(
        index,
        args.question,
        embedder,
        k=args.k,
        mode=args.mode,
        rerank=args.rerank,
        max_per_doc=args.max_per_doc,
        allowed_doc_ids=allowed_doc_ids,
        **_answer_options(args),
    )
    payload = result.to_dict()
    payload["question"] = args.question
    bibliography = bibliography_from_answer(payload)
    if args.json:
        print(json.dumps(bibliography, indent=2))
        return 0
    print(format_bibliography(payload))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    embedder = _resolve(args.embedder)
    index = load_index(args.index)
    questions = load_questions(args.questions)
    report = build_eval_report(
        index,
        embedder,
        questions,
        k=args.k,
        rerank=args.rerank,
    )
    abstain_payload = report["abstain"]
    abstain = AbstainRow(**abstain_payload) if isinstance(abstain_payload, dict) else None
    print(
        format_eval_table(
            _metric_rows(report["metrics"]),
            abstain,
            splits=_metric_rows(report["splits"]),
            faithfulness=float(report["faithfulness"]),
        )
    )
    if args.cutoff > 0.0:
        rows = [
            evaluate_cutoff(index, embedder, questions, cutoff=value, k=args.k, rerank=args.rerank,
                            passage_rerank=args.passage_rerank)
            for value in (0.0, args.cutoff)
        ]
        report["cutoff"] = rows
        print()
        print(format_cutoff_table(rows))
    if args.passage_rerank:
        rows = evaluate_passage_rerank(index, embedder, questions, k=args.k)
        report["passage_rerank"] = rows
        print()
        print(format_rerank_table(rows))
    if args.json:
        write_eval_report(report, args.json)
        print(f"wrote {args.json}")
    return 0


def cmd_ablate(args: argparse.Namespace) -> int:
    embedder = _resolve(args.embedder)
    index = load_index(args.index)
    report = run_ablation(
        index, embedder, load_questions(args.questions), k=args.k, configs=args.config
    )
    print(format_ablation(report, markdown=args.markdown))
    if args.json:
        write_eval_report(report, args.json)
        print(f"wrote {args.json}")
    return 0


def cmd_catalog(args: argparse.Namespace) -> int:
    catalog = build_catalog(
        args.corpus,
        args.index,
        tag=args.tag,
        collection=args.collection,
    )
    if args.export:
        exported = export_catalog(catalog, args.export)
        if args.output:
            args.output.write_text(exported["content"], encoding="utf-8")
            print(f"wrote {args.output}")
        else:
            print(exported["content"], end="")
        return 0
    if args.json:
        print(json.dumps(catalog, indent=2))
        return 0
    stale = "stale" if catalog["stale"] else "current"
    tag_note = f" · tag {catalog['tag']}" if catalog.get("tag") else ""
    collection_note = (
        f" · collection {catalog['collection']}" if catalog.get("collection") else ""
    )
    print(
        f"{catalog['document_count']} documents · fingerprint {catalog['corpus_fingerprint'][:12]} "
        f"· index {stale}{tag_note}{collection_note}"
    )
    for item in catalog["documents"]:
        chunks = item["chunk_count"] if item["chunk_count"] is not None else "?"
        tags = ",".join(item.get("tags") or []) or "-"
        collection_name = item.get("collection") or "-"
        print(
            f"{item['doc_id']:<18} {item['title']}  "
            f"({item['words']} words, {chunks} chunks, tags {tags}, collection {collection_name})"
        )
    return 0


def cmd_related(args: argparse.Namespace) -> int:
    embedder = _resolve(args.embedder)
    index = load_index(args.index)
    result = related_sources(
        index,
        embedder,
        args.doc_id,
        k=args.k,
        mode=args.mode,
        corpus_dir=args.corpus,
    )
    result["encoder"] = embedder.name
    result["index_encoder"] = index.encoder_name
    result["aligned"] = encoders_aligned(embedder.name, index.encoder_name)
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    print(f"{result['title']} ({result['doc_id']})")
    print(f"{result['count']} related sources")
    for item in result["related"]:
        print(f"{item['rank']}. {item['title']} ({item['doc_id']})")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    document = get_document(args.doc_id, args.corpus)
    payload = document_payload(document)
    if args.outline:
        result = build_outline(document.text)
        result["doc_id"] = document.doc_id
        result["title"] = document.title
        if args.json:
            print(json.dumps(result, indent=2))
            return 0
        print(f"{payload['title']} ({payload['doc_id']})")
        print(f"{result['count']} outline sections")
        for section in result["sections"]:
            print(f"{section['index']}. {section['start']}-{section['end']}  {section['title']}")
        return 0
    if args.search:
        result = search_source(document.text, args.search)
        result["doc_id"] = document.doc_id
        result["title"] = document.title
        if args.json:
            print(json.dumps(result, indent=2))
            return 0
        print(f"{payload['title']} ({payload['doc_id']})")
        print(f"{result['count']} matching passages for {result['query']}")
        for match in result["matches"]:
            print(f"{match['index']}. {match['start']}-{match['end']}  {match['snippet']}")
        return 0
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    print(f"{payload['title']} ({payload['doc_id']})")
    tags = ",".join(payload.get("tags") or []) or "-"
    collection_name = payload.get("collection") or "-"
    print(
        f"{payload['path']} · {payload['words']} words · {payload['sha256'][:12]} · "
        f"tags {tags} · collection {collection_name}"
    )
    print()
    print(payload["text"])
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    report = validate_corpus(args.corpus)
    if args.json:
        print(json.dumps(report, indent=2))
    elif report["ok"]:
        print(f"Corpus ok: {report['document_count']} documents.")
    else:
        print("Corpus validation failed:")
        for issue in report["issues"]:
            print(f"- {issue}")
    return 0 if report["ok"] else 1


def cmd_status(args: argparse.Namespace) -> int:
    catalog = build_catalog(args.corpus, args.index)
    stale = index_is_stale(args.corpus, args.index)
    print(f"documents: {catalog['document_count']}")
    print(f"fingerprint: {catalog['corpus_fingerprint']}")
    print(f"stale: {str(stale).lower()}")
    try:
        index = load_index(args.index)
    except (FileNotFoundError, ValueError) as exc:
        print(f"index: missing ({exc})")
        return 1
    embedder = _resolve(args.embedder)
    aligned = encoders_aligned(embedder.name, index.encoder_name)
    print(f"chunks: {len(index.chunks)}")
    print(f"index_encoder: {index.encoder_name}")
    print(f"query_encoder: {embedder.name}")
    print(f"aligned: {str(aligned).lower()}")
    return 0 if aligned and not stale else 1


def cmd_settings(args: argparse.Namespace) -> int:
    path = args.settings
    current = load_settings(path)
    updates = {
        "k": args.k if args.k is not None else current["k"],
        "mode": args.mode if args.mode is not None else current["mode"],
        "max_per_doc": args.max_per_doc if args.max_per_doc is not None else current["max_per_doc"],
        "rerank": current["rerank"] if args.rerank is None else args.rerank,
    }
    changed = any(
        value is not None for value in (args.k, args.mode, args.max_per_doc, args.rerank)
    )
    settings = save_settings(updates, path) if changed else current
    if args.json:
        print(json.dumps(settings, indent=2))
        return 0
    print(f"k: {settings['k']}")
    print(f"mode: {settings['mode']}")
    print(f"max_per_doc: {settings['max_per_doc']}")
    print(f"rerank: {str(settings['rerank']).lower()}")
    return 0


def cmd_replace(args: argparse.Namespace) -> int:
    text = args.path.read_text(encoding="utf-8")
    embedder = _resolve(args.embedder)
    result = replace_document(
        args.corpus,
        args.index,
        doc_id=args.doc_id,
        text=text,
        embedder=embedder,
        filename=args.filename,
    )
    print(
        f"replaced {result['doc_id']} as {result['filename']} "
        f"and reindexed {result['chunks']} chunks"
    )
    return 0


def cmd_upload(args: argparse.Namespace) -> int:
    text = args.path.read_text(encoding="utf-8")
    embedder = _resolve(args.embedder)
    result = upload_document(
        args.corpus,
        args.index,
        filename=args.path.name,
        text=text,
        embedder=embedder,
        replace=args.replace,
    )
    print(
        f"uploaded {result['doc_id']} as {result['filename']} "
        f"and reindexed {result['chunks']} chunks"
    )
    return 0


def cmd_copy(args: argparse.Namespace) -> int:
    embedder = _resolve(args.embedder)
    index = load_index(args.index)
    _selected_tag, tag_doc_ids = resolve_tag_filter(args.tag, args.corpus)
    _selected_collection, collection_doc_ids = resolve_collection_filter(
        args.collection, args.corpus
    )
    allowed_doc_ids = intersect_doc_ids(tag_doc_ids, collection_doc_ids)
    result = answer_question(
        index,
        args.question,
        embedder,
        k=args.k,
        mode=args.mode,
        rerank=args.rerank,
        max_per_doc=args.max_per_doc,
        allowed_doc_ids=allowed_doc_ids,
        **_answer_options(args),
    )
    citations = result.citations
    style = args.style or str(load_citation_style(args.citation_style)["style"])
    if args.index_number is not None:
        if args.index_number < 1 or args.index_number > len(citations):
            raise ValueError(f"Citation index out of range: {args.index_number}")
        content = copy_citation_text(citations[args.index_number - 1], style=style)
    else:
        content = copy_citations_text(citations, question=args.question, style=style)
    print(content)
    return 0


def cmd_feedback(args: argparse.Namespace) -> int:
    path = args.feedback
    if args.list:
        marks = load_answer_feedback(path)
        if args.json:
            print(json.dumps({"marks": marks}, indent=2))
            return 0
        if not marks:
            print("No answer feedback.")
            return 0
        for item in marks:
            label = "helpful" if item.get("helpful") else "not helpful"
            print(f"{label}  {item['question']}")
        return 0
    if not args.question:
        raise ValueError("Question is empty")
    if args.helpful is None:
        stored = get_answer_feedback(args.question, path)
        if args.json:
            print(json.dumps({"feedback": stored}, indent=2))
            return 0
        if stored is None:
            print("No feedback for that question.")
            return 0
        print("helpful" if stored.get("helpful") else "not helpful")
        return 0
    record = save_answer_feedback(args.question, args.helpful, path)
    print("helpful" if record["helpful"] else "not helpful")
    return 0


def cmd_citation_style(args: argparse.Namespace) -> int:
    path = args.citation_style
    if args.style:
        saved = save_citation_style(args.style, path)
    else:
        saved = load_citation_style(path)
    if args.json:
        print(json.dumps(saved, indent=2))
        return 0
    print(saved["style"])
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    embedder = _resolve(args.embedder)
    index = load_index(args.index)
    _selected_tag, tag_doc_ids = resolve_tag_filter(args.tag, args.corpus)
    _selected_collection, collection_doc_ids = resolve_collection_filter(
        args.collection, args.corpus
    )
    allowed_doc_ids = intersect_doc_ids(tag_doc_ids, collection_doc_ids)
    result = answer_question(
        index,
        args.question,
        embedder,
        k=args.k,
        mode=args.mode,
        rerank=args.rerank,
        max_per_doc=args.max_per_doc,
        allowed_doc_ids=allowed_doc_ids,
        **_answer_options(args),
    )
    payload = result.to_dict()
    payload["question"] = args.question
    exported = export_answer(payload, args.format)
    if args.output:
        args.output.write_text(exported["content"], encoding="utf-8")
        print(f"wrote {args.output}")
    else:
        print(exported["content"], end="")
    return 0


def cmd_session(args: argparse.Namespace) -> int:
    path = args.session
    if args.clear:
        clear_session(path)
        print("cleared reading session")
        return 0
    if args.export:
        exported = export_session(args.export, path)
        if args.output:
            args.output.write_text(exported["content"], encoding="utf-8")
            print(f"wrote {args.output}")
        else:
            print(exported["content"], end="")
        return 0
    lookups = load_session(path)
    if args.json:
        print(json.dumps({"lookups": lookups}, indent=2))
        return 0
    if not lookups:
        print("No lookups in this reading session.")
        return 0
    for item in lookups:
        print(f"{item['id']}  {item['question']}")
    return 0


def cmd_recent(args: argparse.Namespace) -> int:
    path = args.recent
    if args.clear:
        clear_recent_questions(path)
        print("cleared recent questions")
        return 0
    questions = load_recent_questions(path)
    if args.json:
        print(json.dumps({"questions": questions}, indent=2))
        return 0
    if not questions:
        print("No recent questions.")
        return 0
    for item in questions:
        tag = f"  tag={item['tag']}" if item.get("tag") else ""
        print(
            f"{item['id']}  {item['mode']}  k={item['k']}  "
            f"max_per_doc={item['max_per_doc']}{tag}  {item['question']}"
        )
    return 0


def cmd_unanswered(args: argparse.Namespace) -> int:
    if args.clear:
        clear_unanswered(args.unanswered)
        print("cleared unanswered questions")
        return 0
    if args.dismiss:
        if not dismiss_unanswered(args.dismiss, args.unanswered):
            raise ValueError(f"Unknown unanswered question: {args.dismiss}")
        print(f"dismissed {args.dismiss}")
        return 0
    summary = summarize_unanswered(args.unanswered)
    print(json.dumps(summary, indent=2) if args.json else format_unanswered(summary))
    return 0


def cmd_notes(args: argparse.Namespace) -> int:
    path = args.notes
    if args.notes_command == "list":
        notes = load_source_notes(path)
        if args.json:
            print(json.dumps({"notes": notes}, indent=2))
            return 0
        if not notes:
            print("No source notes.")
            return 0
        for item in notes:
            print(f"{item['doc_id']}  {item['text']}")
        return 0
    if args.notes_command == "show":
        document = get_document(args.doc_id, args.corpus)
        stored = get_source_note(document.doc_id, path)
        if args.json:
            print(json.dumps({"note": stored}, indent=2))
            return 0
        if stored is None:
            print("No personal note on that source.")
            return 0
        print(stored["text"])
        return 0
    if args.notes_command == "save":
        document = get_document(args.doc_id, args.corpus)
        record = save_source_note(
            document.doc_id,
            args.text,
            title=document.title,
            path=path,
        )
        print(f"saved {record['doc_id']}")
        return 0
    delete_source_note(args.doc_id, path)
    print(f"cleared {args.doc_id}")
    return 0


def cmd_bookmarks(args: argparse.Namespace) -> int:
    path = args.bookmarks
    if args.bookmarks_command == "list":
        bookmarks = load_bookmarks(path)
        if args.json:
            print(json.dumps({"bookmarks": bookmarks}, indent=2))
            return 0
        if not bookmarks:
            print("No passage bookmarks.")
            return 0
        for item in bookmarks:
            snippet = str(item.get("snippet") or "").strip() or "(span)"
            print(f"{item['id']}  {item['doc_id']}  {snippet}")
        return 0
    if args.bookmarks_command == "add":
        document = get_document(args.doc_id, args.corpus)
        record = save_bookmark(
            document.doc_id,
            title=document.title,
            snippet=args.snippet or "",
            start=args.start,
            end=args.end,
            path=path,
        )
        print(f"saved {record['id']}")
        return 0
    delete_bookmark(args.bookmark_id, path)
    print(f"deleted {args.bookmark_id}")
    return 0


def cmd_saved(args: argparse.Namespace) -> int:
    path = args.saved
    if args.saved_command == "list":
        queries = load_saved_queries(path)
        if args.json:
            print(json.dumps({"queries": queries}, indent=2))
            return 0
        if not queries:
            print("No saved queries.")
            return 0
        for item in queries:
            print(
                f"{item['id']}  {item['mode']}  k={item['k']}  "
                f"max_per_doc={item['max_per_doc']}  {item['question']}"
            )
        return 0
    if args.saved_command == "add":
        record = save_query(
            args.question,
            mode=args.mode,
            k=args.k,
            max_per_doc=args.max_per_doc,
            path=path,
        )
        print(f"saved {record['id']}")
        return 0
    delete_saved_query(args.query_id, path)
    print(f"deleted {args.query_id}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn

        from citewell.api import app
    except ImportError:
        print(
            'Serving requires FastAPI. Install with: pip install -e ".[serve]"',
            file=sys.stderr,
        )
        return 1
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="citewell",
        description="Hybrid retrieval with citations.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Chunk the corpus and build the hybrid index")
    _add_shared(ingest)
    ingest.add_argument("--corpus", type=Path, default=default_corpus_dir())
    ingest.add_argument("--size", type=int, default=120)
    ingest.add_argument("--overlap", type=int, default=30)
    ingest.set_defaults(func=cmd_ingest)

    settings = sub.add_parser("settings", help="Show or update reading-room defaults")
    settings.add_argument("--settings", type=Path, default=default_settings_path())
    settings.add_argument("--k", type=int)
    settings.add_argument("--mode", choices=["bm25", "dense", "hybrid"])
    settings.add_argument("--max-per-doc", type=int)
    settings.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=None)
    settings.add_argument("--json", action="store_true")
    settings.set_defaults(func=cmd_settings)

    upload = sub.add_parser("upload", help="Add a markdown note and rebuild the index")
    _add_shared(upload)
    upload.add_argument("path", type=Path)
    upload.add_argument("--corpus", type=Path, default=default_corpus_dir())
    upload.add_argument("--replace", action="store_true")
    upload.set_defaults(func=cmd_upload)

    replace = sub.add_parser("replace", help="Replace an existing note and rebuild the index")
    _add_shared(replace)
    replace.add_argument("doc_id")
    replace.add_argument("path", type=Path)
    replace.add_argument("--corpus", type=Path, default=default_corpus_dir())
    replace.add_argument("--filename")
    replace.set_defaults(func=cmd_replace)

    catalog = sub.add_parser("catalog", help="List corpus documents, hashes, and chunk counts")
    catalog.add_argument("--corpus", type=Path, default=default_corpus_dir())
    catalog.add_argument("--index", type=Path, default=default_index_dir())
    catalog.add_argument("--tag")
    catalog.add_argument("--collection")
    catalog.add_argument("--json", action="store_true")
    catalog.add_argument("--export", choices=["markdown", "json", "text"])
    catalog.add_argument("--output", type=Path)
    catalog.set_defaults(func=cmd_catalog)

    related = sub.add_parser("related", help="List sources related to one open note")
    _add_shared(related)
    related.add_argument("doc_id")
    related.add_argument("--corpus", type=Path, default=default_corpus_dir())
    related.add_argument("--k", type=int, default=5)
    related.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    related.add_argument("--json", action="store_true")
    related.set_defaults(func=cmd_related)

    show = sub.add_parser("show", help="Print one corpus document by id")
    show.add_argument("doc_id")
    show.add_argument("--corpus", type=Path, default=default_corpus_dir())
    show.add_argument("--search", help="Find matching passages inside this note")
    show.add_argument(
        "--outline",
        action="store_true",
        help="Print a reading outline for this note",
    )
    show.add_argument("--json", action="store_true")
    show.set_defaults(func=cmd_show)

    validate = sub.add_parser("validate", help="Check corpus front matter, ids, and bodies")
    validate.add_argument("--corpus", type=Path, default=default_corpus_dir())
    validate.add_argument("--json", action="store_true")
    validate.set_defaults(func=cmd_validate)

    ask = sub.add_parser("ask", help="Answer a question with citations")
    _add_shared(ask)
    ask.add_argument("question")
    ask.add_argument("--k", type=int, default=4)
    ask.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    ask.add_argument("--rerank", action="store_true")
    _add_answer_options(ask)
    ask.add_argument("--max-per-doc", type=int, default=2)
    ask.add_argument("--corpus", type=Path, default=default_corpus_dir())
    ask.add_argument("--tag")
    ask.add_argument("--collection")
    ask.add_argument("--recent", type=Path, default=default_recent_questions_path())
    ask.add_argument("--session", type=Path, default=default_session_path())
    ask.add_argument("--unanswered", type=Path, default=default_unanswered_path())
    ask.set_defaults(func=cmd_ask)

    ev = sub.add_parser("eval", help="Report answerable Recall@k/MRR and abstain accuracy")
    _add_shared(ev)
    ev.add_argument("--questions", type=Path, default=default_eval_path())
    ev.add_argument("--k", type=int, default=5)
    ev.add_argument("--rerank", action="store_true")
    _add_answer_options(ev)
    ev.add_argument("--json", type=Path, help="Write per-question traces and split metrics")
    ev.set_defaults(func=cmd_eval)

    ablate = sub.add_parser("ablate", help="Compare retrieval configurations on the eval set")
    _add_shared(ablate)
    ablate.add_argument("--questions", type=Path, default=default_eval_path())
    ablate.add_argument("--k", type=int, default=5)
    ablate.add_argument("--config", action="append", choices=[c.name for c in CONFIGS])
    ablate.add_argument("--markdown", action="store_true")
    ablate.add_argument("--json", type=Path, help="Write the full comparison")
    ablate.set_defaults(func=cmd_ablate)

    status = sub.add_parser("status", help="Report corpus freshness and encoder alignment")
    _add_shared(status)
    status.add_argument("--corpus", type=Path, default=default_corpus_dir())
    status.set_defaults(func=cmd_status)

    bibliography = sub.add_parser(
        "bibliography",
        help="List the sources cited in the current answer",
    )
    _add_shared(bibliography)
    bibliography.add_argument("question")
    bibliography.add_argument("--k", type=int, default=4)
    bibliography.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    bibliography.add_argument("--rerank", action="store_true")
    _add_answer_options(bibliography)
    bibliography.add_argument("--max-per-doc", type=int, default=2)
    bibliography.add_argument("--corpus", type=Path, default=default_corpus_dir())
    bibliography.add_argument("--tag")
    bibliography.add_argument("--collection")
    bibliography.add_argument("--json", action="store_true")
    bibliography.set_defaults(func=cmd_bibliography)

    copy = sub.add_parser("copy", help="Print one citation or the current answer's citations")
    _add_shared(copy)
    copy.add_argument("question")
    copy.add_argument("--citation", dest="index_number", type=int)
    copy.add_argument("--k", type=int, default=4)
    copy.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    copy.add_argument("--rerank", action="store_true")
    _add_answer_options(copy)
    copy.add_argument("--max-per-doc", type=int, default=2)
    copy.add_argument("--corpus", type=Path, default=default_corpus_dir())
    copy.add_argument("--tag")
    copy.add_argument("--collection")
    copy.add_argument("--style", choices=["card", "apa", "mla", "chicago"])
    copy.add_argument("--citation-style", type=Path, default=default_citation_style_path())
    copy.set_defaults(func=cmd_copy)

    citation_style = sub.add_parser(
        "citation-style",
        help="Show or set the citation style kept for the reading session",
    )
    citation_style.add_argument("style", nargs="?", choices=["card", "apa", "mla", "chicago"])
    citation_style.add_argument(
        "--citation-style",
        type=Path,
        default=default_citation_style_path(),
    )
    citation_style.add_argument("--json", action="store_true")
    citation_style.set_defaults(func=cmd_citation_style)

    feedback = sub.add_parser("feedback", help="Mark an answer helpful or not helpful")
    feedback.add_argument("question", nargs="?")
    feedback.add_argument("--helpful", dest="helpful", action="store_true", default=None)
    feedback.add_argument("--not-helpful", dest="helpful", action="store_false")
    feedback.add_argument("--list", action="store_true")
    feedback.add_argument("--feedback", type=Path, default=default_answer_feedback_path())
    feedback.add_argument("--json", action="store_true")
    feedback.set_defaults(func=cmd_feedback)

    export = sub.add_parser("export", help="Export an answer and its citations")
    _add_shared(export)
    export.add_argument("question")
    export.add_argument("--format", choices=["markdown", "json", "text"], default="markdown")
    export.add_argument("--output", type=Path)
    export.add_argument("--k", type=int, default=4)
    export.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    export.add_argument("--rerank", action="store_true")
    _add_answer_options(export)
    export.add_argument("--max-per-doc", type=int, default=2)
    export.add_argument("--corpus", type=Path, default=default_corpus_dir())
    export.add_argument("--tag")
    export.add_argument("--collection")
    export.set_defaults(func=cmd_export)

    session = sub.add_parser("session", help="Show, export, or clear the reading session")
    session.add_argument("--session", type=Path, default=default_session_path())
    session.add_argument("--json", action="store_true")
    session.add_argument("--clear", action="store_true")
    session.add_argument("--export", choices=["markdown", "json", "text"])
    session.add_argument("--output", type=Path)
    session.set_defaults(func=cmd_session)

    recent = sub.add_parser("recent", help="List or clear recent asks")
    recent.add_argument("--recent", type=Path, default=default_recent_questions_path())
    recent.add_argument("--json", action="store_true")
    recent.add_argument("--clear", action="store_true")
    recent.set_defaults(func=cmd_recent)

    unanswered = sub.add_parser("unanswered", help="List or dismiss questions that abstained")
    unanswered.add_argument("--unanswered", type=Path, default=default_unanswered_path())
    unanswered.add_argument("--dismiss", metavar="ID")
    unanswered.add_argument("--clear", action="store_true")
    unanswered.add_argument("--json", action="store_true")
    unanswered.set_defaults(func=cmd_unanswered)

    notes = sub.add_parser("notes", help="List, save, or clear personal notes on source documents")
    notes_sub = notes.add_subparsers(dest="notes_command", required=True)
    notes_list = notes_sub.add_parser("list", help="List personal source notes")
    notes_list.add_argument("--notes", type=Path, default=default_source_notes_path())
    notes_list.add_argument("--json", action="store_true")
    notes_list.set_defaults(func=cmd_notes)
    notes_show = notes_sub.add_parser("show", help="Show the personal note on one source")
    notes_show.add_argument("doc_id")
    notes_show.add_argument("--corpus", type=Path, default=default_corpus_dir())
    notes_show.add_argument("--notes", type=Path, default=default_source_notes_path())
    notes_show.add_argument("--json", action="store_true")
    notes_show.set_defaults(func=cmd_notes)
    notes_save = notes_sub.add_parser("save", help="Save a personal note on one source")
    notes_save.add_argument("doc_id")
    notes_save.add_argument("--text", required=True)
    notes_save.add_argument("--corpus", type=Path, default=default_corpus_dir())
    notes_save.add_argument("--notes", type=Path, default=default_source_notes_path())
    notes_save.set_defaults(func=cmd_notes, json=False)
    notes_clear = notes_sub.add_parser("clear", help="Clear the personal note on one source")
    notes_clear.add_argument("doc_id")
    notes_clear.add_argument("--notes", type=Path, default=default_source_notes_path())
    notes_clear.set_defaults(func=cmd_notes, json=False)

    bookmarks = sub.add_parser("bookmarks", help="List, save, or delete passage bookmarks")
    bookmarks_sub = bookmarks.add_subparsers(dest="bookmarks_command", required=True)
    bookmarks_list = bookmarks_sub.add_parser("list", help="List passage bookmarks")
    bookmarks_list.add_argument("--bookmarks", type=Path, default=default_bookmarks_path())
    bookmarks_list.add_argument("--json", action="store_true")
    bookmarks_list.set_defaults(func=cmd_bookmarks)
    bookmarks_add = bookmarks_sub.add_parser("add", help="Save a cited passage")
    bookmarks_add.add_argument("doc_id")
    bookmarks_add.add_argument("--snippet", default="")
    bookmarks_add.add_argument("--start", type=int)
    bookmarks_add.add_argument("--end", type=int)
    bookmarks_add.add_argument("--corpus", type=Path, default=default_corpus_dir())
    bookmarks_add.add_argument("--bookmarks", type=Path, default=default_bookmarks_path())
    bookmarks_add.set_defaults(func=cmd_bookmarks, json=False)
    bookmarks_remove = bookmarks_sub.add_parser("remove", help="Delete a passage bookmark by id")
    bookmarks_remove.add_argument("bookmark_id")
    bookmarks_remove.add_argument("--bookmarks", type=Path, default=default_bookmarks_path())
    bookmarks_remove.set_defaults(func=cmd_bookmarks, json=False)

    saved = sub.add_parser("saved", help="List, save, or delete reading-room queries")
    saved_sub = saved.add_subparsers(dest="saved_command", required=True)
    saved_list = saved_sub.add_parser("list", help="List saved queries")
    saved_list.add_argument("--saved", type=Path, default=default_saved_queries_path())
    saved_list.add_argument("--json", action="store_true")
    saved_list.set_defaults(func=cmd_saved)
    saved_add = saved_sub.add_parser("add", help="Save a query")
    saved_add.add_argument("question")
    saved_add.add_argument("--saved", type=Path, default=default_saved_queries_path())
    saved_add.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    saved_add.add_argument("--k", type=int, default=4)
    saved_add.add_argument("--max-per-doc", type=int, default=2)
    saved_add.set_defaults(func=cmd_saved, json=False)
    saved_remove = saved_sub.add_parser("remove", help="Delete a saved query by id")
    saved_remove.add_argument("query_id")
    saved_remove.add_argument("--saved", type=Path, default=default_saved_queries_path())
    saved_remove.set_defaults(func=cmd_saved, json=False)

    serve = sub.add_parser("serve", help="Run the FastAPI server")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError, ImportError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
