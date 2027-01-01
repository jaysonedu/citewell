from fastapi.testclient import TestClient

from citewell.api import app
from citewell.catalog import get_document
from citewell.passage import locate_passage
from citewell.paths import default_corpus_dir

client = TestClient(app)


def test_locate_passage_prefers_snippet_then_span() -> None:
    text = "Overlap repeats the tail of the previous window. Later text follows."
    snippet = locate_passage(text, snippet="Overlap repeats the tail of the previous window.")
    assert snippet["matched"] == "snippet"
    assert snippet["start"] == 0
    span = locate_passage(text, snippet="missing passage", start=0, end=7)
    assert span["matched"] == "span"
    assert span["text"] == "Overlap"
    missing = locate_passage(text, snippet="not in the note")
    assert missing["matched"] is None


def test_document_preview_highlights_supporting_passage() -> None:
    document = get_document("chunking", default_corpus_dir())
    snippet = "Overlap is how many tokens from the previous window are repeated"
    located = locate_passage(document.text, snippet=snippet)
    assert located["matched"] == "snippet"
    response = client.get(
        "/documents/chunking",
        params={"snippet": snippet, "start": 0, "end": 12},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["highlight"]["matched"] == "snippet"
    assert payload["highlight"]["text"]
    assert payload["highlight"]["text"] in payload["text"]


def test_ask_citations_include_source_spans() -> None:
    response = client.post("/ask", json={"question": "Why does chunking use overlap?", "k": 4})
    assert response.status_code == 200
    citation = response.json()["citations"][0]
    assert citation["start"] >= 0
    assert citation["end"] > citation["start"]
    preview = client.get(
        f"/documents/{citation['doc_id']}",
        params={
            "snippet": citation["snippet"],
            "start": citation["start"],
            "end": citation["end"],
        },
    )
    assert preview.status_code == 200
    highlight = preview.json()["highlight"]
    assert highlight["matched"] in {"snippet", "span"}
    assert highlight["text"]


def test_reading_room_opens_citations_at_passage() -> None:
    script = client.get("/static/app.js").text
    assert "supporting-passage" in script
    assert "data-snippet" in script
    assert "highlight" in script
    html = client.get("/").text
    assert 'id="reader"' in html
