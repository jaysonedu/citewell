import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from citewell.api import app, reset_runtime
from citewell.cli import main
from citewell.embeddings import HashingEmbedder
from citewell.paths import default_corpus_dir
from citewell.upload import upload_document

client = TestClient(app)

NOTE = """---
id: desk-notes
title: Desk notes
---

The reading room can add a handbook note and rebuild the index before the next lookup.
"""


def _copy_corpus(tmp_path: Path) -> Path:
    corpus = tmp_path / "corpus"
    shutil.copytree(default_corpus_dir(), corpus)
    return corpus


def test_upload_reindexes_and_rejects_duplicates(tmp_path) -> None:
    corpus = _copy_corpus(tmp_path)
    index_dir = tmp_path / "index"
    result = upload_document(
        corpus,
        index_dir,
        filename="13-desk-notes.md",
        text=NOTE,
        embedder=HashingEmbedder(),
    )
    assert result["doc_id"] == "desk-notes"
    assert result["reindexed"] is True
    assert (corpus / "13-desk-notes.md").is_file()
    try:
        upload_document(
            corpus,
            index_dir,
            filename="13-desk-notes.md",
            text=NOTE,
            embedder=HashingEmbedder(),
        )
    except FileExistsError:
        pass
    else:
        raise AssertionError("duplicate upload should fail")


def test_upload_api_uses_temp_corpus(tmp_path, monkeypatch) -> None:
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
        assert created.json()["doc_id"] == "desk-notes"
        preview = client.get("/documents/desk-notes")
        assert preview.status_code == 200
        assert "rebuild the index" in preview.json()["text"]
        again = client.post(
            "/documents",
            json={"filename": "13-desk-notes.md", "text": NOTE},
        )
        assert again.status_code == 409
        bad = client.post(
            "/documents",
            json={"filename": "../escape.md", "text": NOTE},
        )
        assert bad.status_code == 400
    finally:
        reset_runtime()


def test_upload_cli(tmp_path, capsys) -> None:
    corpus = _copy_corpus(tmp_path)
    index_dir = tmp_path / "index"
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
    assert "desk-notes" in capsys.readouterr().out
    assert (corpus / "13-desk-notes.md").is_file()


def test_reading_room_exposes_upload_form() -> None:
    html = client.get("/").text
    assert 'id="upload-form"' in html
    script = client.get("/static/app.js").text
    assert '"/documents"' in script
