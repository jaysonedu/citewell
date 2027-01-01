import json

import pytest
from fastapi.testclient import TestClient

from citewell.answer import AnswerResult
from citewell.api import app
from citewell.cli import main
from citewell.paths import default_corpus_dir
from citewell.retrieve import ingest_and_index
from citewell.unanswered import (
    MAX_UNANSWERED,
    clear_unanswered,
    dismiss_unanswered,
    format_unanswered,
    load_unanswered,
    record_outcome,
    summarize_unanswered,
)

client = TestClient(app)
OFF_TOPIC = "What is the capital of France?"


def _result(question: str, abstained: bool = True) -> AnswerResult:
    return AnswerResult(question, "", [], [], abstained=abstained,
                        abstain_reason="no_hits" if abstained else None)


def test_repeats_are_counted_and_answers_resolve(tmp_path) -> None:
    path = tmp_path / "u.json"
    assert record_outcome(_result("fine", False), path) is None
    assert not path.exists()
    first = record_outcome(_result(OFF_TOPIC), path)
    record_outcome(_result("Who won the France cup?"), path)
    again = record_outcome(_result("what is the capital of france"), path)
    assert again["id"] == first["id"] and again["count"] == 2
    summary = summarize_unanswered(path)
    assert summary["count"] == 2 and summary["total_asks"] == 3
    assert summary["questions"][0]["id"] == first["id"]
    assert summary["gap_terms"][0] == {"term": "france", "questions": 2}
    assert "france (2)" in format_unanswered(summary)
    record_outcome(_result(OFF_TOPIC, False), path)
    assert len(load_unanswered(path)) == 1
    assert not dismiss_unanswered("missing", path)
    assert dismiss_unanswered(load_unanswered(path)[0]["id"], path)
    assert format_unanswered(clear_unanswered(path)) == "No unanswered questions."


def test_log_is_capped(tmp_path) -> None:
    path = tmp_path / "u.json"
    for i in range(MAX_UNANSWERED + 2):
        record_outcome(_result(f"question number{i}"), path)
    assert len(load_unanswered(path)) == MAX_UNANSWERED


@pytest.fixture
def store(tmp_path, monkeypatch):
    path = tmp_path / "u.json"
    monkeypatch.setattr("citewell.api.default_unanswered_path", lambda: path)
    return path


def test_unanswered_api(store) -> None:
    client.post("/ask", json={"question": "Why does chunking use overlap?"})
    client.post("/export", json={"question": OFF_TOPIC})
    assert client.get("/unanswered").json()["count"] == 0
    client.post("/ask", json={"question": OFF_TOPIC})
    item = client.get("/unanswered").json()["questions"][0]
    assert item["reason"] == "low_coverage"
    assert "france" in item["missing_terms"]
    assert item["closest"]["doc_id"]
    assert client.delete(f"/unanswered/{item['id']}").json()["count"] == 0
    assert client.delete(f"/unanswered/{item['id']}").status_code == 404
    client.post("/ask", json={"question": OFF_TOPIC})
    assert client.delete("/unanswered").json()["count"] == 0
    store.write_text("{}")
    assert client.get("/unanswered").status_code == 500
    assert client.post("/ask", json={"question": OFF_TOPIC}).status_code == 200


def test_unanswered_cli(tmp_path, capsys) -> None:
    index_dir = tmp_path / "index"
    ingest_and_index(default_corpus_dir(), index_dir, embedder_name="hash")
    log = ["--unanswered", str(tmp_path / "u.json")]
    state = ["--recent", str(tmp_path / "r.json"), "--session", str(tmp_path / "s.json")]
    ask = ["ask", OFF_TOPIC, "--index", str(index_dir), "--embedder", "hash", *state, *log]
    assert main(ask) == 0
    capsys.readouterr()
    assert main(["unanswered", *log, "--json"]) == 0
    item = json.loads(capsys.readouterr().out)["questions"][0]
    assert main(["unanswered", *log]) == 0
    assert OFF_TOPIC in capsys.readouterr().out
    assert main(["unanswered", *log, "--dismiss", item["id"]]) == 0
    assert main(["unanswered", *log, "--dismiss", item["id"]]) == 1
    assert main(["unanswered", *log, "--clear"]) == 0


def test_reading_room_exposes_unanswered() -> None:
    assert 'id="unanswered"' in client.get("/").text
    assert "/unanswered" in client.get("/static/app.js").text
