import json

from fastapi.testclient import TestClient

from citewell.api import app
from citewell.cli import main
from citewell.session import (
    MAX_SESSION_LOOKUPS,
    clear_session,
    export_session,
    load_session,
    record_session_lookup,
)

client = TestClient(app)


def _lookup(question: str, abstained: bool = False) -> dict[str, object]:
    return {
        "question": question,
        "mode": "hybrid",
        "k": 4,
        "max_per_doc": 2,
        "abstained": abstained,
        "answer": "Abstain." if abstained else "Overlap keeps boundary sentences.",
        "citations": []
        if abstained
        else [
            {
                "title": "Chunking",
                "doc_id": "chunking",
                "chunk_id": "chunking::0",
                "snippet": "Overlap keeps boundary sentences.",
                "start": 0,
                "end": 32,
            }
        ],
    }


def test_session_records_and_caps_lookups(tmp_path) -> None:
    path = tmp_path / "session.json"
    record_session_lookup(_lookup("Why does chunking use overlap?"), path)
    assert load_session(path)[0]["question"] == "Why does chunking use overlap?"
    for index in range(MAX_SESSION_LOOKUPS + 2):
        record_session_lookup(_lookup(f"Question {index}?"), path)
    assert len(load_session(path)) == MAX_SESSION_LOOKUPS
    exported = export_session("markdown", path)
    assert exported["filename"].endswith(".md")
    assert "citewell reading session" in exported["content"]
    clear_session(path)
    assert load_session(path) == []
    empty = export_session("text", path)
    assert "No lookups" in empty["content"]


def test_session_export_api_records_asks(tmp_path, monkeypatch) -> None:
    path = tmp_path / "session.json"
    monkeypatch.setattr("citewell.api.default_session_path", lambda: path)
    client.delete("/session")
    asked = client.post("/ask", json={"question": "Why does chunking use overlap?", "k": 4})
    assert asked.status_code == 200
    listed = client.get("/session")
    assert listed.status_code == 200
    lookups = listed.json()["lookups"]
    assert lookups[-1]["question"] == "Why does chunking use overlap?"
    exported = client.post("/session-export", json={"format": "json"})
    assert exported.status_code == 200
    payload = json.loads(exported.json()["content"])
    assert payload["lookups"][-1]["citations"]
    citation_export = client.post(
        "/export",
        json={"question": "Why does chunking use overlap?", "format": "markdown"},
    )
    assert citation_export.status_code == 200
    assert citation_export.json()["filename"] != exported.json()["filename"]
    bad = client.post("/session-export", json={"format": "pdf"})
    assert bad.status_code == 400
    client.delete("/session")
    assert client.get("/session").json()["lookups"] == []


def test_session_cli_exports_file(tmp_path, capsys) -> None:
    path = tmp_path / "session.json"
    record_session_lookup(_lookup("Why does chunking use overlap?"), path)
    output = tmp_path / "session.md"
    assert (
        main(
            [
                "session",
                "--session",
                str(path),
                "--export",
                "markdown",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert "wrote" in capsys.readouterr().out
    text = output.read_text(encoding="utf-8")
    assert "Why does chunking use overlap?" in text
    assert "chunking::0" in text


def test_reading_room_exposes_session_export() -> None:
    html = client.get("/").text
    assert 'id="export-session"' in html
    script = client.get("/static/app.js").text
    assert "/session-export" in script
    assert "/export" in script
