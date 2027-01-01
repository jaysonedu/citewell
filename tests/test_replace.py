import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from citewell.api import app, reset_runtime
from citewell.catalog import index_is_stale
from citewell.cli import main
from citewell.corpus import document_digest, load_corpus
from citewell.embeddings import HashingEmbedder
from citewell.paths import default_corpus_dir
from citewell.replace import replace_document
from citewell.retrieve import ingest_and_index
from citewell.upload import upload_document

client = TestClient(app)

NOTE = """---
id: desk-notes
title: Desk notes
tags: [desk]
collection: retrieval
---

The reading room can add a handbook note and rebuild the index before the next lookup.
"""

REPLACED = """---
id: desk-notes
title: Desk notes revised
tags: [desk]
collection: retrieval
---

The reading room can replace an existing handbook note and rebuild the index.
"""


def _copy_corpus(tmp_path: Path) -> Path:
    corpus = tmp_path / "corpus"
    shutil.copytree(default_corpus_dir(), corpus)
    return corpus


def test_replace_rewrites_note_and_rebuilds_index(tmp_path: Path) -> None:
    corpus = _copy_corpus(tmp_path)
    index_dir = tmp_path / "index"
    upload_document(
        corpus,
        index_dir,
        filename="13-desk-notes.md",
        text=NOTE,
        embedder=HashingEmbedder(),
    )
    before = {doc.doc_id: document_digest(doc) for doc in load_corpus(corpus)}
    result = replace_document(
        corpus,
        index_dir,
        doc_id="desk-notes",
        text=REPLACED,
        embedder=HashingEmbedder(),
    )
    assert result["replaced"] is True
    assert result["reindexed"] is True
    assert result["title"] == "Desk notes revised"
    assert result["previous_sha256"] == before["desk-notes"]
    assert result["sha256"] != before["desk-notes"]
    assert "replace an existing handbook note" in result["text"]
    assert index_is_stale(corpus, index_dir) is False
    try:
        replace_document(
            corpus,
            index_dir,
            doc_id="desk-notes",
            text=REPLACED.replace("id: desk-notes", "id: other-notes"),
            embedder=HashingEmbedder(),
        )
        raise AssertionError("replacement must keep the original id")
    except ValueError as exc:
        assert "must stay desk-notes" in str(exc)


def test_replace_api_uses_temp_corpus(tmp_path, monkeypatch) -> None:
    corpus = _copy_corpus(tmp_path)
    index_dir = tmp_path / "index"
    monkeypatch.setenv("CITEWELL_CORPUS", str(corpus))
    monkeypatch.setenv("CITEWELL_INDEX", str(index_dir))
    monkeypatch.setenv("CITEWELL_EMBEDDER", "hash")
    reset_runtime()
    try:
        created = client.post(
            "/documents",
            json={"filename": "13-desk-notes.md", "text": NOTE},
        )
        assert created.status_code == 200
        replaced = client.put(
            "/documents/desk-notes",
            json={"text": REPLACED},
        )
        assert replaced.status_code == 200
        payload = replaced.json()
        assert payload["replaced"] is True
        assert payload["title"] == "Desk notes revised"
        preview = client.get("/documents/desk-notes")
        assert preview.status_code == 200
        assert "replace an existing handbook note" in preview.json()["text"]
        missing = client.put("/documents/not-a-note", json={"text": REPLACED})
        assert missing.status_code == 404
        ready = client.get("/ready")
        assert ready.status_code == 200
        assert ready.json()["aligned"] is True
        assert ready.json()["stale"] is False
    finally:
        reset_runtime()


def test_replace_cli(tmp_path, capsys) -> None:
    corpus = _copy_corpus(tmp_path)
    index_dir = tmp_path / "index"
    ingest_and_index(corpus, index_dir, embedder_name="hash")
    note = tmp_path / "13-desk-notes.md"
    note.write_text(NOTE, encoding="utf-8")
    assert (
        main(
            [
                "upload",
                "--embedder",
                "hash",
                "--corpus",
                str(corpus),
                "--index",
                str(index_dir),
                str(note),
            ]
        )
        == 0
    )
    capsys.readouterr()
    note.write_text(REPLACED, encoding="utf-8")
    assert (
        main(
            [
                "replace",
                "--embedder",
                "hash",
                "--corpus",
                str(corpus),
                "--index",
                str(index_dir),
                "desk-notes",
                str(note),
            ]
        )
        == 0
    )
    assert "replaced desk-notes" in capsys.readouterr().out
    saved = (corpus / "13-desk-notes.md").read_text(encoding="utf-8")
    assert "Desk notes revised" in saved


def test_reading_room_exposes_replace_form() -> None:
    html = client.get("/").text
    assert 'id="replace-form"' in html
    assert 'id="replace-form" class="upload-form" hidden' in html
    script = client.get("/static/app.js").text
    styles = client.get("/static/styles.css").text
    assert 'method: "PUT"' in script
    assert "Replace and reindex" in html
    assert ".upload-form[hidden]" in styles
