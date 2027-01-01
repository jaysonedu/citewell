from fastapi.testclient import TestClient

from citewell.api import app
from citewell.citation_style import (
    load_citation_style,
    reset_citation_style,
    save_citation_style,
)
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


def test_citation_styles_format_copied_text() -> None:
    card = copy_citation_text(CITATION, style="card")
    assert card.startswith("Chunking with overlap")
    apa = copy_citation_text(CITATION, style="apa")
    assert apa == (
        'Chunking with overlap and source spans (chunking). '
        '"Overlap repeats the tail of the previous window."'
    )
    mla = copy_citation_text(CITATION, style="mla")
    assert mla.startswith('"Overlap repeats')
    chicago = copy_citations_text([CITATION], question="Why overlap?", style="chicago")
    assert "chicago" not in chicago
    assert "chunking::0" in chicago
    try:
        copy_citation_text(CITATION, style="ieee")
        raise AssertionError("unknown style should fail")
    except ValueError as exc:
        assert "Unknown citation style" in str(exc)


def test_citation_style_is_kept_for_the_session(tmp_path, monkeypatch) -> None:
    style_path = tmp_path / "citation-style.json"
    session_path = tmp_path / "session.json"
    monkeypatch.setattr("citewell.api.default_citation_style_path", lambda: style_path)
    monkeypatch.setattr("citewell.api.default_session_path", lambda: session_path)
    reset_citation_style(style_path)
    client.delete("/session")
    initial = client.get("/citation-style")
    assert initial.status_code == 200
    assert initial.json()["style"] == "card"
    saved = client.put("/citation-style", json={"style": "apa"})
    assert saved.status_code == 200
    assert saved.json()["style"] == "apa"
    assert client.get("/citation-style").json()["style"] == "apa"
    copied = client.post("/citation-copy", json={"citation": CITATION.model_dump()})
    assert copied.status_code == 200
    assert copied.json()["style"] == "apa"
    assert copied.json()["content"].startswith("Chunking with overlap and source spans (chunking).")
    asked = client.post("/ask", json={"question": "Why does chunking use overlap?", "k": 3})
    assert asked.status_code == 200
    assert asked.json()["citation_style"] == "apa"
    session = client.get("/session")
    assert session.status_code == 200
    assert session.json()["citation_style"] == "apa"
    bad = client.put("/citation-style", json={"style": "ieee"})
    assert bad.status_code == 400
    client.delete("/session")
    assert client.get("/citation-style").json()["style"] == "card"
    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["aligned"] is True


def test_citation_style_cli(tmp_path, capsys) -> None:
    path = tmp_path / "citation-style.json"
    save_citation_style("mla", path)
    assert load_citation_style(path)["style"] == "mla"
    ingest_and_index(default_corpus_dir(), default_index_dir(), embedder_name="hash")
    assert (
        main(
            [
                "citation-style",
                "apa",
                "--citation-style",
                str(path),
            ]
        )
        == 0
    )
    assert "apa" in capsys.readouterr().out
    assert (
        main(
            [
                "copy",
                "--embedder",
                "hash",
                "--style",
                "mla",
                "--citation",
                "1",
                "Why does chunking use overlap?",
            ]
        )
        == 0
    )
    copied = capsys.readouterr().out
    assert copied.strip().startswith('"')


def test_reading_room_exposes_citation_style() -> None:
    html = client.get("/").text
    assert 'id="citation-style"' in html
    script = client.get("/static/app.js").text
    assert "/citation-style" in script
    assert "citationStyle" in script
