import json

from fastapi.testclient import TestClient

from citewell.api import app
from citewell.cli import main
from citewell.saved import delete_saved_query, load_saved_queries, save_query

client = TestClient(app)


def test_save_query_deduplicates_and_deletes(tmp_path) -> None:
    path = tmp_path / "saved-queries.json"
    first = save_query("Why does chunking use overlap?", mode="hybrid", k=4, path=path)
    again = save_query("Why does chunking use overlap?", mode="hybrid", k=4, path=path)
    assert first["id"] == again["id"]
    assert len(load_saved_queries(path)) == 1
    delete_saved_query(str(first["id"]), path)
    assert load_saved_queries(path) == []


def test_saved_query_api_round_trip(tmp_path, monkeypatch) -> None:
    path = tmp_path / "saved-queries.json"
    monkeypatch.setattr("citewell.api.default_saved_queries_path", lambda: path)
    created = client.post(
        "/saved-queries",
        json={"question": "What do BM25 k1 and b control?", "mode": "bm25", "k": 3},
    )
    assert created.status_code == 200
    record = created.json()
    assert record["question"] == "What do BM25 k1 and b control?"
    assert record["mode"] == "bm25"
    listed = client.get("/saved-queries")
    assert listed.status_code == 200
    assert listed.json()["queries"][0]["id"] == record["id"]
    removed = client.delete(f"/saved-queries/{record['id']}")
    assert removed.status_code == 200
    assert client.get("/saved-queries").json()["queries"] == []
    missing = client.delete("/saved-queries/missing")
    assert missing.status_code == 404


def test_saved_query_cli(tmp_path, capsys) -> None:
    path = tmp_path / "saved-queries.json"
    assert main(["saved", "add", "Why does chunking use overlap?", "--saved", str(path)]) == 0
    added = capsys.readouterr().out.strip()
    query_id = added.split()[1]
    assert main(["saved", "list", "--saved", str(path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["queries"][0]["id"] == query_id
    assert main(["saved", "remove", query_id, "--saved", str(path)]) == 0
    assert load_saved_queries(path) == []


def test_reading_room_exposes_saved_queries() -> None:
    html = client.get("/").text
    assert "Saved queries" in html
    assert 'id="save-query"' in html
    script = client.get("/static/app.js").text
    assert "/saved-queries" in script
