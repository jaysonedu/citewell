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


def test_ask_rejects_empty_question() -> None:
    response = client.post("/ask", json={"question": "   "})
    assert response.status_code in {400, 422}


def test_reading_room_serves_html() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "citewell" in response.text
    assert "Question" in response.text
