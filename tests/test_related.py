import json

from fastapi.testclient import TestClient

from citewell.api import app, get_runtime
from citewell.catalog import get_document
from citewell.cli import main
from citewell.paths import default_corpus_dir, default_index_dir
from citewell.related import related_query, related_sources
from citewell.retrieve import ingest_and_index

client = TestClient(app)


def test_related_query_uses_title_and_opening_words() -> None:
    document = get_document("chunking", default_corpus_dir())
    query = related_query(document)
    assert document.title in query
    assert "Chunking" in query or "chunk" in query.lower()
    assert "overlap" in query.lower()


def test_related_sources_exclude_the_open_note() -> None:
    ingest_and_index(default_corpus_dir(), default_index_dir(), embedder_name="hash")
    index, embedder = get_runtime()
    result = related_sources(index, embedder, "chunking", k=4)
    assert result["doc_id"] == "chunking"
    assert result["count"] >= 1
    ids = [item["doc_id"] for item in result["related"]]
    assert "chunking" not in ids
    assert len(ids) == len(set(ids))
    assert result["related"][0]["title"]
    assert result["related"][0]["excerpt"]


def test_related_sources_api_lists_other_notes() -> None:
    opened = client.get("/documents/chunking")
    assert opened.status_code == 200
    response = client.get("/documents/chunking/related", params={"k": 4})
    assert response.status_code == 200
    payload = response.json()
    assert payload["doc_id"] == "chunking"
    assert payload["count"] >= 1
    first = payload["related"][0]
    assert first["doc_id"] != "chunking"
    preview = client.get(f"/documents/{first['doc_id']}")
    assert preview.status_code == 200
    assert preview.json()["title"] == first["title"]
    missing = client.get("/documents/not-a-note/related")
    assert missing.status_code == 404
    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["aligned"] is True
    assert payload.get("encoder") == payload.get("index_encoder")


def test_related_cli(capsys) -> None:
    ingest_and_index(default_corpus_dir(), default_index_dir(), embedder_name="hash")
    assert main(["related", "chunking", "--embedder", "hash", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["doc_id"] == "chunking"
    assert payload["count"] >= 1
    assert payload["related"][0]["doc_id"] != "chunking"
    assert main(["related", "chunking", "--embedder", "hash"]) == 0
    output = capsys.readouterr().out
    assert "chunking" in output
    assert payload["related"][0]["title"] in output


def test_reading_room_exposes_related_sources() -> None:
    html = client.get("/").text
    assert 'id="related-sources"' in html
    assert "Related sources" in html
    script = client.get("/static/app.js").text
    assert "/related" in script
    assert "related-sources" in script
