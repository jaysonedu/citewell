import json

from fastapi.testclient import TestClient

from citewell.api import app
from citewell.cli import main
from citewell.feedback import get_answer_feedback, load_answer_feedback, save_answer_feedback

client = TestClient(app)

QUESTION = "Why does chunking use overlap?"


def test_answer_feedback_replaces_the_previous_mark(tmp_path) -> None:
    path = tmp_path / "answer-feedback.json"
    first = save_answer_feedback(QUESTION, True, path)
    assert first["helpful"] is True
    again = save_answer_feedback(QUESTION, False, path)
    assert again["helpful"] is False
    assert len(load_answer_feedback(path)) == 1
    stored = get_answer_feedback("why does chunking use overlap?", path)
    assert stored is not None
    assert stored["helpful"] is False


def test_answer_feedback_api_shows_mark_when_question_reopens(tmp_path, monkeypatch) -> None:
    path = tmp_path / "answer-feedback.json"
    recent_path = tmp_path / "recent-questions.json"
    monkeypatch.setattr("citewell.api.default_answer_feedback_path", lambda: path)
    monkeypatch.setattr("citewell.api.default_recent_questions_path", lambda: recent_path)
    asked = client.post("/ask", json={"question": QUESTION, "k": 4})
    assert asked.status_code == 200
    assert asked.json()["feedback"] is None
    marked = client.put("/answer-feedback", json={"question": QUESTION, "helpful": True})
    assert marked.status_code == 200
    assert marked.json()["helpful"] is True
    reopened = client.post("/ask", json={"question": QUESTION, "k": 4})
    assert reopened.status_code == 200
    assert reopened.json()["feedback"]["helpful"] is True
    listed = client.get("/answer-feedback", params={"question": QUESTION})
    assert listed.status_code == 200
    assert listed.json()["feedback"]["helpful"] is True
    changed = client.put("/answer-feedback", json={"question": QUESTION, "helpful": False})
    assert changed.status_code == 200
    again = client.post("/ask", json={"question": QUESTION, "k": 4})
    assert again.json()["feedback"]["helpful"] is False
    missing = client.get("/answer-feedback", params={"question": "What is the capital of France?"})
    assert missing.status_code == 200
    assert missing.json()["feedback"] is None
    blank = client.put("/answer-feedback", json={"question": "   ", "helpful": True})
    assert blank.status_code in {400, 422}
    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["aligned"] is True


def test_answer_feedback_cli(tmp_path, capsys) -> None:
    path = tmp_path / "answer-feedback.json"
    assert main(["feedback", QUESTION, "--helpful", "--feedback", str(path)]) == 0
    assert "helpful" in capsys.readouterr().out
    assert main(["feedback", "--list", "--feedback", str(path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["marks"][0]["question"] == QUESTION
    assert payload["marks"][0]["helpful"] is True
    assert main(["feedback", QUESTION, "--not-helpful", "--feedback", str(path)]) == 0
    stored = get_answer_feedback(QUESTION, path)
    assert stored is not None
    assert stored["helpful"] is False


def test_reading_room_exposes_answer_feedback() -> None:
    html = client.get("/").text
    assert 'id="answer-panel"' in html
    script = client.get("/static/app.js").text
    assert "/answer-feedback" in script
    assert "data-feedback" in script
    assert "Not helpful" in script
