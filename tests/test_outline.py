import json

from fastapi.testclient import TestClient

from citewell.api import app
from citewell.catalog import get_document
from citewell.cli import main
from citewell.outline import build_outline
from citewell.paths import default_corpus_dir, default_index_dir
from citewell.retrieve import ingest_and_index

client = TestClient(app)


def test_outline_uses_markdown_headings_when_present() -> None:
    text = "# Overlap\n\nKeep the tail.\n\n## Spans\n\nStore start and end."
    outline = build_outline(text)
    assert outline["kind"] == "headings"
    assert outline["count"] == 2
    first = outline["sections"][0]
    assert first["title"] == "Overlap"
    assert first["level"] == 1
    assert text[first["start"] : first["end"]].startswith("# Overlap")
    second = outline["sections"][1]
    assert second["title"] == "Spans"
    assert second["level"] == 2


def test_outline_falls_back_to_paragraphs() -> None:
    document = get_document("chunking", default_corpus_dir())
    outline = build_outline(document.text)
    assert outline["kind"] == "paragraphs"
    assert outline["count"] >= 3
    first = outline["sections"][0]
    assert first["start"] == 0
    assert document.text[first["start"] : first["end"]].strip()
    assert "Retrievers score passages" in str(first["title"])
    later = outline["sections"][1]
    assert later["start"] > first["start"]
    assert later["end"] > later["start"]


def test_outline_api_returns_jumpable_sections() -> None:
    document = get_document("chunking", default_corpus_dir())
    response = client.get("/documents/chunking/outline")
    assert response.status_code == 200
    payload = response.json()
    assert payload["doc_id"] == "chunking"
    assert payload["count"] >= 3
    section = payload["sections"][1]
    preview = client.get(
        "/documents/chunking",
        params={"start": section["start"], "end": section["end"]},
    )
    assert preview.status_code == 200
    highlight = preview.json()["highlight"]
    assert highlight["matched"] in {"snippet", "span"}
    assert highlight["start"] == section["start"]
    assert document.text[section["start"] : section["end"]].strip()
    missing = client.get("/documents/not-a-note/outline")
    assert missing.status_code == 404
    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["aligned"] is True


def test_show_cli_prints_outline(capsys) -> None:
    ingest_and_index(default_corpus_dir(), default_index_dir(), embedder_name="hash")
    assert main(["show", "chunking", "--outline", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["count"] >= 3
    assert payload["sections"][0]["title"]
    assert main(["show", "chunking", "--outline"]) == 0
    output = capsys.readouterr().out
    assert "outline" in output.lower()
    assert "Chunking with overlap" in output


def test_reading_room_exposes_reading_outline() -> None:
    html = client.get("/").text
    assert 'id="reading-outline"' in html
    assert "Reading outline" in html
    script = client.get("/static/app.js").text
    assert "/outline" in script
    assert "reading-outline" in script
