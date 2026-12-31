import json

from fastapi.testclient import TestClient

from citewell.api import app, get_runtime, reset_runtime
from citewell.embeddings import HASH_ENCODER_NAME, HashingEmbedder
from citewell.paths import default_corpus_dir
from citewell.retrieve import ingest_and_index

client = TestClient(app)


def test_live_does_not_require_index() -> None:
    response = client.get("/live")
    assert response.status_code == 200
    assert response.json()["status"] == "live"
    assert response.headers["X-Request-Id"]


def test_ready_and_config_follow_persisted_encoder() -> None:
    ready = client.get("/ready")
    assert ready.status_code == 200
    payload = ready.json()
    assert payload["status"] == "ready"
    assert payload["aligned"] is True
    assert payload["encoder"] == payload["index_encoder"]
    config = client.get("/config")
    assert config.status_code == 200
    body = config.json()
    assert body["encoder"] == body["index_encoder"]
    assert body["modes"] == ["bm25", "dense", "hybrid"]
    assert body["question_max_length"] == 500
    assert body["abstain_coverage"] == 0.34


def test_ask_rejects_overlong_question() -> None:
    response = client.post("/ask", json={"question": "overlap " * 80, "k": 3})
    assert response.status_code == 422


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


def test_catalog_and_document_preview() -> None:
    catalog = client.get("/catalog")
    assert catalog.status_code == 200
    payload = catalog.json()
    assert payload["document_count"] >= 8
    assert payload["stale"] is False
    first = payload["documents"][0]
    assert first["sha256"]
    assert first["excerpt"]
    preview = client.get("/documents/bm25")
    assert preview.status_code == 200
    body = preview.json()
    assert body["doc_id"] == "bm25"
    assert body["text"]
    missing = client.get("/documents/not-a-note")
    assert missing.status_code == 404


def test_ask_returns_answer_and_citations() -> None:
    response = client.post("/ask", json={"question": "Why does chunking use overlap?", "k": 4})
    assert response.status_code == 200
    payload = response.json()
    assert payload["answer"]
    assert payload["citations"]
    assert payload["grounded"] is True
    assert payload["sources"]
    first = payload["citations"][0]
    assert first["title"]
    assert first["snippet"]
    assert first["doc_id"]
    assert first["chunk_id"]
    assert payload["retrieval"]["mode"] == "hybrid"
    assert payload["retrieval"]["k"] == 4
    assert payload["retrieval"]["max_per_doc"] == 2
    assert payload["retrieval"]["encoder"]
    assert payload["aligned"] is True
    assert payload["encoder"] == payload["index_encoder"]
    assert payload["retrieval"]["aligned"] is True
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
    payload = response.json()
    assert "rerank_available" in payload
    assert payload["encoder"] == payload["index_encoder"]
    assert payload["stale"] is False
    assert payload["documents"] >= 8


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
    assert 'id="runtime-meta"' in response.text
    assert 'id="inspector"' in response.text
    assert 'id="reader"' in response.text
    assert 'id="history"' in response.text
    assert 'id="lookup-hint"' in response.text
    assert "encoder mismatch" not in response.text
    script = client.get("/static/app.js")
    assert script.status_code == 200
    assert "encodersAligned" in script.text
    assert "encoder mismatch" in script.text
    assert "showMismatch" in script.text


def test_successful_lookup_reports_aligned_encoders() -> None:
    ready = client.get("/ready")
    assert ready.status_code == 200
    ready_payload = ready.json()
    assert ready_payload["aligned"] is True
    assert ready_payload["encoder"] == ready_payload["index_encoder"]

    response = client.post(
        "/ask",
        json={"question": "Why does chunking use overlap?", "k": 4, "mode": "hybrid"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["abstained"] is False
    assert payload["aligned"] is True
    assert payload["encoder"] == payload["index_encoder"] == ready_payload["encoder"]
    html = client.get("/").text
    assert "encoder mismatch" not in html


def test_runtime_rebuilds_when_index_encoder_mismatches(tmp_path, monkeypatch) -> None:
    ingest_and_index(
        default_corpus_dir(),
        tmp_path,
        embedder=HashingEmbedder(),
    )
    meta_path = tmp_path / "index.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["encoder_name"] = "sentence-transformers/all-MiniLM-L6-v2"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    monkeypatch.setenv("CITEWELL_EMBEDDER", "hash")
    monkeypatch.setattr("citewell.api.default_index_dir", lambda: tmp_path)
    reset_runtime()
    try:
        index, embedder = get_runtime()
        assert embedder.name == HASH_ENCODER_NAME
        assert index.encoder_name == HASH_ENCODER_NAME
        rebuilt = json.loads(meta_path.read_text(encoding="utf-8"))
        assert rebuilt["encoder_name"] == HASH_ENCODER_NAME
        response = client.post(
            "/ask",
            json={"question": "Why does chunking use overlap?", "k": 3, "mode": "hybrid"},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["encoder"] == HASH_ENCODER_NAME
        assert payload["aligned"] is True
        assert payload["index_encoder"] == HASH_ENCODER_NAME
    finally:
        reset_runtime()


def test_minilm_alias_index_stays_aligned_for_lookup(tmp_path, monkeypatch) -> None:
    class FakeMiniLM(HashingEmbedder):
        def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
            super().__init__()
            self.name = model_name

    ingest_and_index(
        default_corpus_dir(),
        tmp_path,
        embedder=FakeMiniLM(),
    )
    meta_path = tmp_path / "index.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["encoder_name"] = "all-MiniLM-L6-v2"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    monkeypatch.delenv("CITEWELL_EMBEDDER", raising=False)
    monkeypatch.setattr("citewell.api.MiniLMEmbedder", FakeMiniLM)
    monkeypatch.setattr("citewell.api.default_index_dir", lambda: tmp_path)
    reset_runtime()
    try:
        ready = client.get("/ready")
        assert ready.status_code == 200
        ready_payload = ready.json()
        assert ready_payload["aligned"] is True
        assert ready_payload["encoder"] == "sentence-transformers/all-MiniLM-L6-v2"

        response = client.post(
            "/ask",
            json={"question": "Why does chunking use overlap?", "k": 4, "mode": "hybrid"},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["abstained"] is False
        assert payload["aligned"] is True
        assert payload["encoder"] == "sentence-transformers/all-MiniLM-L6-v2"
        html = client.get("/").text
        assert "encoder mismatch" not in html
        script = client.get("/static/app.js").text
        assert "encodersAligned(live, persisted)" in script
        assert "!namesMatch" in script
    finally:
        reset_runtime()

