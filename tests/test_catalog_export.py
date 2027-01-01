import json

from fastapi.testclient import TestClient

from citewell.api import app
from citewell.catalog import build_catalog
from citewell.catalog_export import export_catalog
from citewell.cli import main
from citewell.paths import default_corpus_dir, default_index_dir

client = TestClient(app)


def test_catalog_export_includes_titles_tags_and_hashes() -> None:
    catalog = build_catalog(default_corpus_dir(), default_index_dir())
    markdown = export_catalog(catalog, "markdown")
    assert markdown["filename"].endswith(".md")
    assert "Sparse retrieval with BM25" in markdown["content"]
    assert "sparse" in markdown["content"]
    first = catalog["documents"][0]
    assert first["sha256"] in markdown["content"]
    text = export_catalog(catalog, "text")
    assert "citewell catalog" in text["content"]
    encoded = json.loads(export_catalog(catalog, "json")["content"])
    titles = {item["title"] for item in encoded["documents"]}
    assert "Sparse retrieval with BM25" in titles
    assert all(item["sha256"] and "tags" in item for item in encoded["documents"])
    filtered = export_catalog(
        build_catalog(default_corpus_dir(), default_index_dir(), collection="serving"),
        "json",
    )
    payload = json.loads(filtered["content"])
    assert payload["collection"] == "serving"
    assert {item["doc_id"] for item in payload["documents"]} == {"local-rag"}


def test_catalog_export_api_and_unknown_format() -> None:
    response = client.get("/catalog-export", params={"format": "markdown"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["filename"] == "citewell-catalog.md"
    assert "sha256" in payload["content"]
    tagged = client.get("/catalog-export", params={"format": "json", "tag": "serving"})
    assert tagged.status_code == 200
    body = json.loads(tagged.json()["content"])
    assert {item["doc_id"] for item in body["documents"]} == {"local-rag"}
    bad = client.get("/catalog-export", params={"format": "pdf"})
    assert bad.status_code == 400
    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["aligned"] is True


def test_catalog_export_cli_writes_file(tmp_path, capsys) -> None:
    output = tmp_path / "catalog.md"
    assert (
        main(
            [
                "catalog",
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
    assert "Sparse retrieval with BM25" in text
    assert "sha256" in text


def test_reading_room_exposes_catalog_export() -> None:
    html = client.get("/").text
    assert 'id="export-catalog"' in html
    script = client.get("/static/app.js").text
    assert "/catalog-export" in script
