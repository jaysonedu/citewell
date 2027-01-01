import json

from fastapi.testclient import TestClient

from citewell.api import app
from citewell.catalog import get_document
from citewell.cli import main
from citewell.paths import default_corpus_dir, default_index_dir
from citewell.retrieve import ingest_and_index
from citewell.source_search import search_source

client = TestClient(app)


def test_search_source_finds_overlapping_passages() -> None:
    text = "Overlap repeats the tail. Later overlap keeps the boundary sentence intact."
    result = search_source(text, "overlap")
    assert result["count"] == 2
    first = result["matches"][0]
    assert first["start"] == 0
    assert text[first["start"] : first["end"]].lower() == "overlap"
    second = result["matches"][1]
    assert "overlap" in str(second["snippet"]).lower()
    missing = search_source(text, "reciprocal rank")
    assert missing["count"] == 0
    assert missing["matches"] == []


def test_search_source_rejects_empty_or_overlong_query() -> None:
    try:
        search_source("Overlap keeps the tail.", "   ")
        raise AssertionError("empty query should fail")
    except ValueError as exc:
        assert "empty" in str(exc).lower()
    try:
        search_source("Overlap keeps the tail.", "x" * 201)
        raise AssertionError("overlong query should fail")
    except ValueError as exc:
        assert "longer" in str(exc).lower()


def test_document_search_api_returns_passages() -> None:
    document = get_document("chunking", default_corpus_dir())
    response = client.get("/documents/chunking/search", params={"q": "overlap"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["doc_id"] == "chunking"
    assert payload["query"] == "overlap"
    assert payload["count"] >= 1
    match = payload["matches"][0]
    assert document.text[match["start"] : match["end"]].lower() == "overlap"
    preview = client.get(
        "/documents/chunking",
        params={"start": match["start"], "end": match["end"], "snippet": match["text"]},
    )
    assert preview.status_code == 200
    highlight = preview.json()["highlight"]
    assert highlight["matched"] in {"snippet", "span"}
    assert highlight["start"] == match["start"]
    missing = client.get("/documents/not-a-note/search", params={"q": "overlap"})
    assert missing.status_code == 404
    blank = client.get("/documents/chunking/search", params={"q": "   "})
    assert blank.status_code == 400
    none = client.get("/documents/chunking/search", params={"q": "zzzz-not-in-note"})
    assert none.status_code == 200
    assert none.json()["count"] == 0
    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["aligned"] is True


def test_show_cli_searches_inside_one_note(capsys) -> None:
    ingest_and_index(default_corpus_dir(), default_index_dir(), embedder_name="hash")
    assert main(["show", "chunking", "--search", "overlap", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["count"] >= 1
    assert payload["matches"][0]["text"].lower() == "overlap"
    assert main(["show", "chunking", "--search", "overlap"]) == 0
    output = capsys.readouterr().out
    assert "overlap" in output.lower()
    assert "Chunking with overlap" in output


def test_reading_room_exposes_source_search() -> None:
    html = client.get("/").text
    assert 'id="source-search-form"' in html
    assert 'id="source-search"' in html
    script = client.get("/static/app.js").text
    assert "/search?q=" in script
    assert "source-search-form" in script
    assert "supporting-passage" in script
