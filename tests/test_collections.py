import json
from pathlib import Path

from fastapi.testclient import TestClient

from citewell.api import app
from citewell.catalog import build_catalog
from citewell.cli import main
from citewell.collections import doc_ids_for_collection, resolve_collection_filter
from citewell.corpus import load_corpus, parse_collection
from citewell.embeddings import HashingEmbedder
from citewell.paths import default_corpus_dir
from citewell.retrieve import ingest_and_index, search
from citewell.tags import doc_ids_for_tag

client = TestClient(app)


def test_parse_collection_accepts_name() -> None:
    assert parse_collection("Retrieval") == "retrieval"
    assert parse_collection(["ranking"]) == "ranking"
    assert parse_collection(None) == ""
    try:
        parse_collection(["ranking", "evidence"])
        raise AssertionError("expected multi-collection front matter to fail")
    except ValueError as exc:
        assert "single name" in str(exc)


def test_handbook_notes_expose_collections() -> None:
    documents = load_corpus(default_corpus_dir())
    by_id = {document.doc_id: document for document in documents}
    assert by_id["bm25"].collection == "retrieval"
    assert by_id["citations"].collection == "evidence"
    catalog = build_catalog(default_corpus_dir(), collection="serving")
    ids = {item["doc_id"] for item in catalog["documents"]}
    assert ids == {"local-rag"}
    assert catalog["collection"] == "serving"
    assert "retrieval" in catalog["collections"]
    assert all(item["collection"] == "serving" for item in catalog["documents"])


def test_collection_filter_limits_search_hits(tmp_path: Path) -> None:
    ingest_and_index(default_corpus_dir(), tmp_path, embedder_name="hash")
    from citewell.index import load_index

    index = load_index(tmp_path)
    embedder = HashingEmbedder()
    allowed = doc_ids_for_collection("evidence")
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
    selected, docs = resolve_collection_filter("evidence")
    assert selected == "evidence"
    assert docs == allowed
    ranking_sparse = doc_ids_for_tag("sparse") & doc_ids_for_collection("retrieval")
    assert ranking_sparse == {"bm25"}


def test_catalog_and_search_api_filter_by_collection() -> None:
    catalog = client.get("/catalog", params={"collection": "ranking"})
    assert catalog.status_code == 200
    payload = catalog.json()
    ids = {item["doc_id"] for item in payload["documents"]}
    assert ids == {"hybrid-fusion", "reranking"}
    unknown = client.get("/catalog", params={"collection": "not a collection"})
    assert unknown.status_code == 400

    search = client.get(
        "/search",
        params={
            "q": "k1 saturation",
            "k": 4,
            "mode": "bm25",
            "collection": "retrieval",
        },
    )
    assert search.status_code == 200
    body = search.json()
    assert body["collection"] == "retrieval"
    assert body["hits"]
    allowed = {"why-retrieval", "bm25", "dense-embeddings", "query-handling"}
    assert all(hit["doc_id"] in allowed for hit in body["hits"])
    assert body["aligned"] is True

    ask = client.post(
        "/ask",
        json={
            "question": "What do the BM25 parameters k1 and b control?",
            "k": 3,
            "collection": "retrieval",
        },
    )
    assert ask.status_code == 200
    answer = ask.json()
    assert answer["collection"] == "retrieval"
    assert answer["aligned"] is True
    if not answer["abstained"]:
        assert all(
            citation["doc_id"] in {"why-retrieval", "bm25", "dense-embeddings", "query-handling"}
            for citation in answer["citations"]
        )


def test_catalog_cli_filters_by_collection(capsys) -> None:
    assert main(["catalog", "--collection", "serving", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["collection"] == "serving"
    assert payload["documents"][0]["doc_id"] == "local-rag"


def test_reading_room_exposes_collection_filters() -> None:
    html = client.get("/").text
    assert 'id="ask-collection"' in html
    assert 'id="holdings-collection"' in html
    script = client.get("/static/app.js").text
    assert "catalogCollections" in script
    assert "holdings-collection" in html
