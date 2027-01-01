import json

from fastapi.testclient import TestClient

from citewell.api import app
from citewell.cli import main
from citewell.recent import (
    MAX_RECENT_QUESTIONS,
    clear_recent_questions,
    load_recent_questions,
    record_recent_question,
)
from citewell.saved import load_saved_queries, save_query

client = TestClient(app)


def test_recent_questions_are_capped_and_deduplicated(tmp_path) -> None:
    path = tmp_path / "recent-questions.json"
    first = record_recent_question("Why does chunking use overlap?", path=path)
    again = record_recent_question("Why does chunking use overlap?", mode="bm25", k=3, path=path)
    assert first["question"] == again["question"]
    assert again["mode"] == "bm25"
    loaded = load_recent_questions(path)
    assert len(loaded) == 1
    assert loaded[0]["id"] == again["id"]
    for index in range(MAX_RECENT_QUESTIONS + 3):
        record_recent_question(f"Question {index} about overlap?", path=path)
    assert len(load_recent_questions(path)) == MAX_RECENT_QUESTIONS
    clear_recent_questions(path)
    assert load_recent_questions(path) == []


def test_recent_questions_stay_separate_from_saved_queries(tmp_path) -> None:
    recent_path = tmp_path / "recent-questions.json"
    saved_path = tmp_path / "saved-queries.json"
    record_recent_question("Why does chunking use overlap?", path=recent_path)
    save_query("What do BM25 k1 and b control?", path=saved_path)
    assert load_recent_questions(recent_path)[0]["question"] == "Why does chunking use overlap?"
    assert load_saved_queries(saved_path)[0]["question"] == "What do BM25 k1 and b control?"
    assert load_saved_queries(saved_path)[0]["question"] != load_recent_questions(recent_path)[0][
        "question"
    ]


def test_recent_questions_api_records_asks(tmp_path, monkeypatch) -> None:
    path = tmp_path / "recent-questions.json"
    monkeypatch.setattr("citewell.api.default_recent_questions_path", lambda: path)
    cleared = client.delete("/recent-questions")
    assert cleared.status_code == 200
    asked = client.post("/ask", json={"question": "Why does chunking use overlap?", "k": 4})
    assert asked.status_code == 200
    listed = client.get("/recent-questions")
    assert listed.status_code == 200
    questions = listed.json()["questions"]
    assert questions[0]["question"] == "Why does chunking use overlap?"
    saved = client.get("/saved-queries")
    assert saved.status_code == 200
    assert all(
        item.get("question") != "Why does chunking use overlap?"
        or item.get("id") != questions[0]["id"]
        for item in saved.json()["queries"]
    )
    client.delete("/recent-questions")
    assert client.get("/recent-questions").json()["questions"] == []


def test_recent_cli(tmp_path, capsys) -> None:
    path = tmp_path / "recent-questions.json"
    record_recent_question("Why does chunking use overlap?", path=path)
    assert main(["recent", "--recent", str(path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["questions"][0]["question"] == "Why does chunking use overlap?"
    assert main(["recent", "--recent", str(path), "--clear"]) == 0
    assert load_recent_questions(path) == []


def test_reading_room_exposes_recent_questions() -> None:
    html = client.get("/").text
    assert "Recent questions" in html
    assert 'id="clear-recent"' in html
    script = client.get("/static/app.js").text
    assert "/recent-questions" in script
    assert "sessionStorage" not in script
