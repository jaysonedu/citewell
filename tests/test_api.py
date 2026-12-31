from fastapi.testclient import TestClient

from citewell.api import app

client = TestClient(app)


def test_health_reports_loaded_index() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["index_loaded"] is True
    assert payload["chunks"] >= 8


def test_docs_index_lists_handbook_notes() -> None:
    response = client.get("/docs-index")
    assert response.status_code == 200
    documents = response.json()["documents"]
    ids = {item["doc_id"] for item in documents}
    assert "bm25" in ids
    assert "citations" in ids
    assert 8 <= len(documents) <= 15


def test_ask_returns_answer_and_citations() -> None:
    response = client.post("/ask", json={"question": "Why does chunking use overlap?", "k": 4})
    assert response.status_code == 200
    payload = response.json()
    assert payload["answer"]
    assert payload["citations"]
    first = payload["citations"][0]
    assert first["title"]
    assert first["snippet"]
    assert first["doc_id"]
    assert first["chunk_id"]
    assert payload["retrieval"]["mode"] == "hybrid"
    assert payload["retrieval"]["k"] == 4
    assert payload["retrieval"]["encoder"]
    hit = payload["hits"][0]
    assert hit["bm25_rank"] >= 1
    assert "bm25_score" in hit
    assert hit["dense_rank"] >= 1
    assert "dense_score" in hit
    assert hit["rrf_score"] > 0
    assert first["rrf_score"] == hit["rrf_score"]


def test_ask_honors_retrieval_mode() -> None:
    response = client.post(
        "/ask",
        json={"question": "What do the BM25 parameters k1 and b control?", "k": 3, "mode": "bm25"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["retrieval"]["mode"] == "bm25"
    assert payload["hits"]
    assert all(hit["source"] == "bm25" for hit in payload["hits"])


def test_ask_rejects_unknown_mode() -> None:
    response = client.post(
        "/ask",
        json={"question": "Why does chunking use overlap?", "mode": "sparse"},
    )
    assert response.status_code == 400


def test_search_returns_retrieval_debug() -> None:
    response = client.get(
        "/search",
        params={"q": "reciprocal rank fusion", "k": 3, "mode": "hybrid"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["query"] == "reciprocal rank fusion"
    assert payload["mode"] == "hybrid"
    assert payload["k"] == 3
    assert payload["encoder"]
    assert payload["hits"]
    hit = payload["hits"][0]
    for field in (
        "chunk_id",
        "doc_id",
        "title",
        "score",
        "rank",
        "source",
        "bm25_rank",
        "bm25_score",
        "dense_rank",
        "dense_score",
        "rrf_score",
    ):
        assert field in hit


def test_search_dense_mode() -> None:
    response = client.get("/search", params={"q": "hashing embedder", "k": 2, "mode": "dense"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["mode"] == "dense"
    assert len(payload["hits"]) == 2
    assert all(hit["source"] == "dense" for hit in payload["hits"])


def test_health_reports_rerank_flag() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert "rerank_available" in response.json()


def test_ask_abstains_on_off_topic_question() -> None:
    response = client.post("/ask", json={"question": "What is the capital of France?", "k": 4})
    assert response.status_code == 200
    payload = response.json()
    assert payload["abstained"] is True
    assert payload["citations"] == []
    assert payload["coverage"] < 0.34
    assert payload["retrieval"]["hits"]


def test_ask_rejects_empty_question() -> None:
    response = client.post("/ask", json={"question": "   "})
    assert response.status_code in {400, 422}


def test_reading_room_serves_html() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "citewell" in response.text
    assert "Question" in response.text
    assert 'id="mode"' in response.text
    assert 'id="k"' in response.text
    assert 'id="example-chips"' in response.text
    assert 'id="holdings-filter"' in response.text
