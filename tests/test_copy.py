from fastapi.testclient import TestClient

from citewell.api import app
from citewell.citations import copy_citation_text, copy_citations_text
from citewell.cli import main
from citewell.models import Citation
from citewell.paths import default_corpus_dir, default_index_dir
from citewell.retrieve import ingest_and_index

client = TestClient(app)

CITATION = Citation(
    doc_id="chunking",
    title="Chunking with overlap and source spans",
    chunk_id="chunking::0",
    snippet="Overlap repeats the tail of the previous window.",
    start=0,
    end=48,
)


def test_copy_helpers_format_one_or_many_citations() -> None:
    one = copy_citation_text(CITATION)
    assert "chunking::0" in one
    assert "Overlap repeats" in one
    many = copy_citations_text(
        [CITATION, CITATION.model_dump()],
        question="Why does chunking use overlap?",
    )
    assert many.startswith("Why does chunking use overlap?")
    assert many.count("chunking::0") == 2
    empty = copy_citations_text([], question="What is the capital of France?")
    assert "No citations." in empty


def test_citation_copy_api_returns_clipboard_text() -> None:
    one = client.post(
        "/citation-copy",
        json={"citation": CITATION.model_dump()},
    )
    assert one.status_code == 200
    payload = one.json()
    assert payload["scope"] == "citation"
    assert payload["count"] == 1
    assert "chunking::0" in payload["content"]

    answer = client.post(
        "/ask",
        json={"question": "Why does chunking use overlap?", "k": 3},
    )
    assert answer.status_code == 200
    body = answer.json()
    copied = client.post(
        "/citation-copy",
        json={"question": body["question"], "citations": body.get("citations") or []},
    )
    assert copied.status_code == 200
    copied_body = copied.json()
    assert copied_body["scope"] == "answer"
    if body.get("abstained") or not body.get("citations"):
        assert "No citations." in copied_body["content"]
    else:
        assert body["citations"][0]["chunk_id"] in copied_body["content"]

    blank = client.post("/citation-copy", json={"citation": {"title": "Empty"}})
    assert blank.status_code == 400


def test_copy_cli_prints_citations(capsys) -> None:
    ingest_and_index(default_corpus_dir(), default_index_dir(), embedder_name="hash")
    assert main(["copy", "--embedder", "hash", "Why does chunking use overlap?"]) == 0
    output = capsys.readouterr().out
    assert "Why does chunking use overlap?" in output
    assert main(
        ["copy", "--embedder", "hash", "--citation", "1", "Why does chunking use overlap?"]
    ) == 0
    one = capsys.readouterr().out
    assert one.strip()
    assert "Why does chunking use overlap?" not in one or "chunking" in one.lower()


def test_reading_room_exposes_citation_copy() -> None:
    html = client.get("/").text
    assert 'id="copy-citations"' in html
    script = client.get("/static/app.js").text
    assert "data-copy-citation" in script
    assert "/citation-copy" not in script
    assert "navigator.clipboard" in script
