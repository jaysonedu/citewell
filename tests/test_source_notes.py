import json

from fastapi.testclient import TestClient

from citewell.api import app
from citewell.catalog import get_document
from citewell.cli import main
from citewell.paths import default_corpus_dir
from citewell.source_notes import (
    delete_source_note,
    get_source_note,
    load_source_notes,
    save_source_note,
)

client = TestClient(app)

NOTE_TEXT = "Overlap keeps a boundary sentence intact."


def test_save_source_note_replaces_the_previous_text(tmp_path) -> None:
    path = tmp_path / "source-notes.json"
    first = save_source_note("chunking", NOTE_TEXT, title="Chunking", path=path)
    assert first["doc_id"] == "chunking"
    again = save_source_note("chunking", "A revised reading note.", path=path)
    assert again["text"] == "A revised reading note."
    assert len(load_source_notes(path)) == 1
    stored = get_source_note("chunking", path)
    assert stored is not None
    assert stored["text"] == "A revised reading note."
    delete_source_note("chunking", path)
    assert get_source_note("chunking", path) is None


def test_source_note_api_shows_note_when_source_reopens(tmp_path, monkeypatch) -> None:
    path = tmp_path / "source-notes.json"
    monkeypatch.setattr("citewell.api.default_source_notes_path", lambda: path)
    document = get_document("chunking", default_corpus_dir())
    missing = client.get("/source-notes/chunking")
    assert missing.status_code == 200
    assert missing.json()["note"] is None
    saved = client.put(
        "/source-notes",
        json={"doc_id": "chunking", "text": NOTE_TEXT},
    )
    assert saved.status_code == 200
    assert saved.json()["text"] == NOTE_TEXT
    assert saved.json()["title"] == document.title
    opened = client.get("/documents/chunking")
    assert opened.status_code == 200
    assert opened.json()["source_note"]["text"] == NOTE_TEXT
    listed = client.get("/source-notes")
    assert listed.status_code == 200
    assert listed.json()["notes"][0]["doc_id"] == "chunking"
    changed = client.put(
        "/source-notes",
        json={"doc_id": "chunking", "text": "A revised reading note."},
    )
    assert changed.status_code == 200
    reopened = client.get("/documents/chunking")
    assert reopened.json()["source_note"]["text"] == "A revised reading note."
    unknown = client.put("/source-notes", json={"doc_id": "not-a-note", "text": NOTE_TEXT})
    assert unknown.status_code == 404
    blank = client.put("/source-notes", json={"doc_id": "chunking", "text": "   "})
    assert blank.status_code in {400, 422}
    removed = client.delete("/source-notes/chunking")
    assert removed.status_code == 200
    assert client.get("/documents/chunking").json()["source_note"] is None
    gone = client.delete("/source-notes/chunking")
    assert gone.status_code == 404
    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["aligned"] is True


def test_source_notes_cli(tmp_path, capsys) -> None:
    path = tmp_path / "source-notes.json"
    assert (
        main(
            [
                "notes",
                "save",
                "chunking",
                "--text",
                NOTE_TEXT,
                "--notes",
                str(path),
            ]
        )
        == 0
    )
    assert "saved" in capsys.readouterr().out
    assert main(["notes", "show", "chunking", "--notes", str(path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["note"]["text"] == NOTE_TEXT
    assert main(["notes", "list", "--notes", str(path), "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["notes"][0]["doc_id"] == "chunking"
    assert main(["notes", "clear", "chunking", "--notes", str(path)]) == 0
    assert load_source_notes(path) == []


def test_reading_room_exposes_source_notes() -> None:
    html = client.get("/").text
    assert 'id="source-note-form"' in html
    assert 'id="source-note-text"' in html
    script = client.get("/static/app.js").text
    assert "/source-notes" in script
    assert "source-note-form" in script
    assert "Personal note" in html
