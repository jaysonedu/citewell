import json

from fastapi.testclient import TestClient

from citewell.api import app
from citewell.cli import main
from citewell.export import export_answer

client = TestClient(app)


def test_export_formats_include_citations() -> None:
    payload = {
        "question": "Why does chunking use overlap?",
        "answer": "Overlap repeats the tail of the previous window.",
        "abstained": False,
        "citations": [
            {
                "title": "Chunking",
                "doc_id": "chunking",
                "chunk_id": "chunking::0",
                "snippet": "Overlap repeats the tail of the previous window.",
            }
        ],
    }
    markdown = export_answer(payload, "markdown")
    assert markdown["filename"].endswith(".md")
    assert "Chunking" in markdown["content"]
    assert "chunking::0" in markdown["content"]
    text = export_answer(payload, "text")
    assert "[1] Chunking" in text["content"]
    encoded = json.loads(export_answer(payload, "json")["content"])
    assert encoded["citations"][0]["doc_id"] == "chunking"


def test_export_marks_abstain_without_citations() -> None:
    exported = export_answer(
        {"question": "What is the capital of France?", "answer": "Abstain.", "abstained": True},
        "markdown",
    )
    assert "No citations" in exported["content"]


def test_export_api_and_unknown_format() -> None:
    response = client.post(
        "/export",
        json={"question": "Why does chunking use overlap?", "k": 4, "format": "markdown"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["format"] == "markdown"
    assert "Citations" in payload["content"]
    bad = client.post(
        "/export",
        json={"question": "Why does chunking use overlap?", "format": "pdf"},
    )
    assert bad.status_code == 400


def test_export_cli_writes_file(tmp_path, capsys) -> None:
    output = tmp_path / "citations.md"
    assert (
        main(
            [
                "export",
                "--embedder",
                "hash",
                "--format",
                "markdown",
                "--output",
                str(output),
                "Why does chunking use overlap?",
            ]
        )
        == 0
    )
    assert "wrote" in capsys.readouterr().out
    text = output.read_text(encoding="utf-8")
    assert "Citations" in text
    assert "chunking" in text.lower() or "Chunking" in text


def test_reading_room_exposes_export_buttons() -> None:
    html = client.get("/").text
    assert 'id="export-markdown"' in html
    script = client.get("/static/app.js").text
    assert "/export" in script
