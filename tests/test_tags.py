import json
from pathlib import Path

from fastapi.testclient import TestClient

from citewell.api import app
from citewell.catalog import build_catalog
from citewell.cli import main
from citewell.corpus import load_corpus, parse_tags
from citewell.embeddings import HashingEmbedder
from citewell.paths import default_corpus_dir
from citewell.retrieve import ingest_and_index, search
from citewell.tags import doc_ids_for_tag, resolve_tag_filter

client = TestClient(app)


def test_parse_tags_accepts_list_and_csv() -> None:
    assert parse_tags(["Retrieval", "citations", "retrieval"]) == ["retrieval", "citations"]
    assert parse_tags("dense, ranking") == ["dense", "ranking"]
    assert parse_tags(None) == []


def test_handbook_notes_expose_tags() -> None:
    documents = load_corpus(default_corpus_dir())
    by_id = {document.doc_id: document for document in documents}
    assert "retrieval" in by_id["bm25"].tags
    assert "citations" in by_id["citations"].tags
    catalog = build_catalog(default_corpus_dir(), tag="sparse")
    ids = {item["doc_id"] for item in catalog["documents"]}
    assert ids == {"bm25"}
    assert catalog["tag"] == "sparse"
    assert "retrieval" in catalog["tags"]
    assert all("sparse" in item["tags"] for item in catalog["documents"])


def test_tag_filter_limits_search_hits(tmp_path: Path) -> None:
    ingest_and_index(default_corpus_dir(), tmp_path, embedder_name="hash")
    from citewell.index import load_index

    index = load_index(tmp_path)
    embedder = HashingEmbedder()
    allowed = doc_ids_for_tag("citations")
    hits = search(
        index,
        "quoted snippet citation policy",
        embedder,
        k=4,
        mode="hybrid",
        allowed_doc_ids=allowed,
    )
    assert hits
    assert all(hit.chunk.doc_id in allowed for hit in hits)
    selected, docs = resolve_tag_filter("citations")
    assert selected == "citations"
    assert docs == allowed


def test_catalog_and_search_api_filter_by_tag() -> None:
    catalog = client.get("/catalog", params={"tag": "ranking"})
    assert catalog.status_code == 200
    payload = catalog.json()
    ids = {item["doc_id"] for item in payload["documents"]}
    assert ids == {"hybrid-fusion", "reranking"}
    unknown = client.get("/catalog", params={"tag": "not a tag"})
    assert unknown.status_code == 400

    search = client.get(
        "/search",
        params={"q": "k1 saturation", "k": 4, "mode": "bm25", "tag": "sparse"},
    )
    assert search.status_code == 200
    body = search.json()
    assert body["tag"] == "sparse"
    assert body["hits"]
    assert all(hit["doc_id"] == "bm25" for hit in body["hits"])
    assert body["aligned"] is True

    ask = client.post(
        "/ask",
        json={"question": "What do the BM25 parameters k1 and b control?", "k": 3, "tag": "sparse"},
    )
    assert ask.status_code == 200
    answer = ask.json()
    assert answer["tag"] == "sparse"
    assert answer["aligned"] is True
    if not answer["abstained"]:
        assert all(citation["doc_id"] == "bm25" for citation in answer["citations"])


def test_catalog_cli_filters_by_tag(capsys) -> None:
    assert main(["catalog", "--tag", "serving", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["tag"] == "serving"
    assert payload["documents"][0]["doc_id"] == "local-rag"


def test_reading_room_exposes_tag_filters() -> None:
    html = client.get("/").text
    assert 'id="ask-tag"' in html
    assert 'id="holdings-tag"' in html
    script = client.get("/static/app.js").text
    assert "catalogTags" in script
    assert "holdings-tag" in html
