import json

from fastapi.testclient import TestClient

from citewell.api import app
from citewell.bookmarks import delete_bookmark, load_bookmarks, save_bookmark
from citewell.catalog import get_document
from citewell.cli import main
from citewell.paths import default_corpus_dir

client = TestClient(app)


def test_save_bookmark_deduplicates_and_deletes(tmp_path) -> None:
    path = tmp_path / "bookmarks.json"
    first = save_bookmark(
        "chunking",
        title="Chunking with overlap and source spans",
        snippet="Overlap repeats the tail of the previous window.",
        start=0,
        end=48,
        path=path,
    )
    again = save_bookmark(
        "chunking",
        title="Chunking with overlap and source spans",
        snippet="Overlap repeats the tail of the previous window.",
        start=0,
        end=48,
        path=path,
    )
    assert first["id"] == again["id"]
    assert len(load_bookmarks(path)) == 1
    delete_bookmark(str(first["id"]), path)
    assert load_bookmarks(path) == []


def test_bookmark_api_saves_and_reopens_passage(tmp_path, monkeypatch) -> None:
    path = tmp_path / "bookmarks.json"
    monkeypatch.setattr("citewell.api.default_bookmarks_path", lambda: path)
    document = get_document("chunking", default_corpus_dir())
    snippet = "Overlap is how many tokens from the previous window are repeated"
    created = client.post(
        "/bookmarks",
        json={
            "doc_id": "chunking",
            "snippet": snippet,
            "start": 0,
            "end": 12,
        },
    )
    assert created.status_code == 200
    record = created.json()
    assert record["doc_id"] == "chunking"
    assert record["title"] == document.title
    listed = client.get("/bookmarks")
    assert listed.status_code == 200
    assert listed.json()["bookmarks"][0]["id"] == record["id"]
    preview = client.get(
        f"/documents/{record['doc_id']}",
        params={
            "snippet": record["snippet"],
            "start": record["start"],
            "end": record["end"],
        },
    )
    assert preview.status_code == 200
    highlight = preview.json()["highlight"]
    assert highlight["matched"] in {"snippet", "span"}
    assert highlight["text"]
    removed = client.delete(f"/bookmarks/{record['id']}")
    assert removed.status_code == 200
    assert client.get("/bookmarks").json()["bookmarks"] == []
    missing = client.delete("/bookmarks/missing")
    assert missing.status_code == 404
    unknown = client.post("/bookmarks", json={"doc_id": "not-a-note", "snippet": snippet})
    assert unknown.status_code == 404
    blank = client.post("/bookmarks", json={"doc_id": "chunking"})
    assert blank.status_code == 400
    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["aligned"] is True


def test_bookmark_cli(tmp_path, capsys) -> None:
    path = tmp_path / "bookmarks.json"
    snippet = "Overlap is how many tokens from the previous window are repeated"
    assert (
        main(
            [
                "bookmarks",
                "add",
                "chunking",
                "--snippet",
                snippet,
                "--bookmarks",
                str(path),
            ]
        )
        == 0
    )
    added = capsys.readouterr().out.strip()
    bookmark_id = added.split()[1]
    assert main(["bookmarks", "list", "--bookmarks", str(path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["bookmarks"][0]["id"] == bookmark_id
    assert payload["bookmarks"][0]["doc_id"] == "chunking"
    assert main(["bookmarks", "remove", bookmark_id, "--bookmarks", str(path)]) == 0
    assert load_bookmarks(path) == []


def test_reading_room_exposes_passage_bookmarks() -> None:
    html = client.get("/").text
    assert "Passage bookmarks" in html
    assert 'id="bookmark-passage"' in html
    script = client.get("/static/app.js").text
    assert "/bookmarks" in script
    assert "data-bookmark-id" in script
