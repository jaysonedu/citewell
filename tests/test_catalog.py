from pathlib import Path

from citewell.catalog import build_catalog, get_document, index_is_stale, validate_corpus
from citewell.cli import main
from citewell.corpus import corpus_fingerprint, document_digest, load_corpus
from citewell.ingest import ingest_corpus, load_manifest
from citewell.paths import default_corpus_dir
from citewell.retrieve import ingest_and_index


def _write_note(path: Path, doc_id: str, title: str, body: str) -> None:
    path.write_text(
        f"---\nid: {doc_id}\ntitle: {title}\n---\n\n{body}\n",
        encoding="utf-8",
    )


def test_ingest_manifest_records_hashes_and_chunk_counts(tmp_path: Path) -> None:
    documents, chunks = ingest_corpus(default_corpus_dir(), tmp_path, size=80, overlap=20)
    manifest = load_manifest(tmp_path)
    assert manifest["document_count"] == len(documents)
    assert manifest["chunk_count"] == len(chunks)
    assert manifest["corpus_fingerprint"] == corpus_fingerprint(documents)
    first = manifest["documents"][0]
    assert first["sha256"] == document_digest(documents[0])
    assert first["chunk_count"] >= 1
    assert first["words"] >= 1
    assert not index_is_stale(default_corpus_dir(), tmp_path, chunk_size=80, chunk_overlap=20)


def test_catalog_lists_handbook_documents(tmp_path: Path) -> None:
    ingest_and_index(default_corpus_dir(), tmp_path, embedder_name="hash")
    catalog = build_catalog(default_corpus_dir(), tmp_path)
    ids = {item["doc_id"] for item in catalog["documents"]}
    assert "bm25" in ids
    assert catalog["stale"] is False
    assert catalog["document_count"] == len(catalog["documents"])
    assert all(item["excerpt"] for item in catalog["documents"])
    assert all(item["chunk_count"] >= 1 for item in catalog["documents"])


def test_document_lookup_and_unknown_id() -> None:
    document = get_document("citations", default_corpus_dir())
    assert document.title
    assert document.text
    try:
        get_document("missing-note", default_corpus_dir())
        raise AssertionError("expected unknown document to fail")
    except FileNotFoundError as exc:
        assert "missing-note" in str(exc)


def test_validate_bundled_corpus() -> None:
    report = validate_corpus(default_corpus_dir())
    assert report["ok"] is True
    assert report["document_count"] >= 8
    assert report["issues"] == []


def test_validate_flags_missing_front_matter(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "broken.md").write_text("No header, just a body.\n", encoding="utf-8")
    report = validate_corpus(corpus)
    assert report["ok"] is False
    assert any("front matter" in issue for issue in report["issues"])


def test_catalog_marks_index_stale_after_corpus_edit(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    index_dir = tmp_path / "index"
    corpus.mkdir()
    _write_note(corpus / "one.md", "one", "One", "Chunk overlap keeps boundary sentences.")
    ingest_and_index(corpus, index_dir, embedder_name="hash")
    assert build_catalog(corpus, index_dir)["stale"] is False
    _write_note(
        corpus / "one.md",
        "one",
        "One",
        "Chunk overlap keeps boundary sentences intact after an edit.",
    )
    catalog = build_catalog(corpus, index_dir)
    assert catalog["stale"] is True
    assert index_is_stale(corpus, index_dir)
    live = load_corpus(corpus)
    assert catalog["corpus_fingerprint"] == corpus_fingerprint(live)


def test_cli_catalog_show_and_validate(tmp_path: Path, capsys) -> None:
    ingest_and_index(default_corpus_dir(), tmp_path, embedder_name="hash")
    assert main(["catalog", "--index", str(tmp_path)]) == 0
    catalog_out = capsys.readouterr().out
    assert "bm25" in catalog_out
    assert "current" in catalog_out
    assert main(["show", "chunking"]) == 0
    show_out = capsys.readouterr().out
    assert "chunk" in show_out.lower()
    assert main(["validate"]) == 0
    assert "Corpus ok" in capsys.readouterr().out
    assert main(["status", "--index", str(tmp_path), "--embedder", "hash"]) == 0
    status_out = capsys.readouterr().out
    assert "aligned: true" in status_out
    assert "stale: false" in status_out
