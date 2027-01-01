import json

from fastapi.testclient import TestClient

from citewell.api import app
from citewell.bibliography import bibliography_from_answer, format_bibliography
from citewell.cli import main
from citewell.paths import default_corpus_dir, default_index_dir
from citewell.retrieve import ingest_and_index

client = TestClient(app)

QUESTION = "Why does chunking use overlap?"


def test_bibliography_groups_cited_sources() -> None:
    payload = {
        "question": QUESTION,
        "abstained": False,
        "citations": [
            {
                "doc_id": "chunking",
                "title": "Chunking with overlap and source spans",
                "chunk_id": "chunking::0",
                "snippet": "Overlap repeats the tail of the previous window.",
            },
            {
                "doc_id": "chunking",
                "title": "Chunking with overlap and source spans",
                "chunk_id": "chunking::1",
                "snippet": "A modest overlap keeps boundary sentences intact.",
            },
            {
                "doc_id": "why-retrieval",
                "title": "Why retrieval still matters",
                "chunk_id": "why-retrieval::0",
                "snippet": "Retrieval brings handbook pages into the answer.",
            },
        ],
    }
    bibliography = bibliography_from_answer(payload)
    assert bibliography["count"] == 2
    first = bibliography["entries"][0]
    assert first["doc_id"] == "chunking"
    assert first["citation_indexes"] == [1, 2]
    assert first["chunk_ids"] == ["chunking::0", "chunking::1"]
    text = format_bibliography(payload)
    assert "Bibliography" in text
    assert "Chunking with overlap and source spans" in text
    empty = bibliography_from_answer({"question": "capital", "abstained": True, "citations": []})
    assert empty["count"] == 0
    assert "No sources were cited." in format_bibliography(
        {"question": "capital", "abstained": True, "citations": []}
    )


def test_bibliography_api_lists_sources_cited_in_the_answer() -> None:
    asked = client.post("/ask", json={"question": QUESTION, "k": 4})
    assert asked.status_code == 200
    answer = asked.json()
    assert answer["abstained"] is False
    bibliography = answer["bibliography"]
    assert bibliography["count"] >= 1
    cited = {item["doc_id"] for item in answer["citations"]}
    listed = {item["doc_id"] for item in bibliography["entries"]}
    assert listed == cited
    posted = client.post("/bibliography", json={"question": QUESTION, "k": 4})
    assert posted.status_code == 200
    body = posted.json()
    assert body["count"] == bibliography["count"]
    assert body["entries"][0]["doc_id"] == bibliography["entries"][0]["doc_id"]
    opened = client.get(f"/documents/{body['entries'][0]['doc_id']}")
    assert opened.status_code == 200
    abstained = client.post("/bibliography", json={"question": "What is the capital of France?"})
    assert abstained.status_code == 200
    assert abstained.json()["abstained"] is True
    assert abstained.json()["count"] == 0
    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["aligned"] is True


def test_bibliography_cli(capsys) -> None:
    ingest_and_index(default_corpus_dir(), default_index_dir(), embedder_name="hash")
    assert main(["bibliography", QUESTION, "--embedder", "hash", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["count"] >= 1
    assert payload["entries"][0]["title"]
    assert main(["bibliography", QUESTION, "--embedder", "hash"]) == 0
    output = capsys.readouterr().out
    assert "Bibliography" in output
    assert payload["entries"][0]["title"] in output


def test_reading_room_exposes_used_sources() -> None:
    html = client.get("/").text
    assert 'id="bibliography"' in html
    assert "Bibliography" in html
    script = client.get("/static/app.js").text
    assert "bibliography" in script
    assert "used-sources" in html or "Bibliography" in html
