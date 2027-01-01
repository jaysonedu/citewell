import json

import pytest
from fastapi.testclient import TestClient

from citewell.answer import answer_question
from citewell.api import app
from citewell.cli import main
from citewell.cutoff import DEFAULT_CUTOFF, TermWeights, apply_cutoff
from citewell.embeddings import HashingEmbedder
from citewell.evaluate import evaluate_cutoff, load_questions
from citewell.models import Chunk, Hit
from citewell.paths import default_corpus_dir
from citewell.retrieve import ingest_and_index

client = TestClient(app)
QUESTION = "Why does chunking use overlap?"


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    return ingest_and_index(
        default_corpus_dir(), tmp_path_factory.mktemp("index"), embedder_name="hash"
    )


def _hit(name: str, text: str, score: float, rank: int) -> Hit:
    chunk = Chunk(chunk_id=f"{name}::0", doc_id=name, title=name, text=text, start=0, end=9,
                  ordinal=0)
    return Hit(chunk=chunk, score=score, rank=rank, source="hybrid", bm25_score=score,
               dense_score=score)


def test_cutoff_drops_weak_hits_and_renumbers() -> None:
    hits = [
        _hit("a", "overlap windows", 1.0, 1),
        _hit("b", "unrelated words", 0.1, 2),
        _hit("c", "overlap windows again", 0.9, 3),
    ]
    weights = TermWeights(hit.chunk for hit in hits)
    kept, dropped = apply_cutoff("overlap windows", hits, weights, 0.5)
    assert [hit.chunk.doc_id for hit in kept] == ["a", "c"]
    assert [hit.rank for hit in kept] == [1, 2]
    assert [hit.chunk.doc_id for hit in dropped] == ["b"]
    kept, dropped = apply_cutoff("overlap windows", [hits[1], hits[0]], weights, 1.0)
    assert [hit.chunk.doc_id for hit in kept] == ["b", "a"]
    assert len(apply_cutoff("overlap windows", hits, weights, 0.0)[0]) == 3
    with pytest.raises(ValueError):
        apply_cutoff("overlap", hits, weights, 1.5)


def test_cutoff_trims_citations_and_keeps_abstention(index) -> None:
    embedder = HashingEmbedder()
    full = answer_question(index, QUESTION, embedder)
    trimmed = answer_question(index, QUESTION, embedder, cutoff=DEFAULT_CUTOFF)
    assert 1 <= len(trimmed.citations) < len(full.citations)
    assert len(trimmed.citations) + len(trimmed.dropped) == len(full.citations)
    assert trimmed.citations[0].doc_id == "chunking"
    off_topic = answer_question(index, "What is the capital of France?", embedder, cutoff=0.9)
    assert off_topic.abstained and not off_topic.dropped


def test_cutoff_raises_precision_on_eval(index) -> None:
    embedder = HashingEmbedder()
    questions = load_questions()
    base = evaluate_cutoff(index, embedder, questions, cutoff=0.0)
    cut = evaluate_cutoff(index, embedder, questions, cutoff=DEFAULT_CUTOFF)
    assert cut["citation_precision"] > base["citation_precision"] + 0.2
    assert cut["citation_hit_rate"] >= base["citation_hit_rate"] - 0.03
    assert cut["mean_citations"] < base["mean_citations"]


def test_cutoff_api_and_ui() -> None:
    body = client.post("/ask", json={"question": QUESTION, "cutoff": 0.65}).json()
    assert body["retrieval"]["cutoff"] == 0.65
    assert body["retrieval"]["dropped"]
    assert body["citations"][0]["relevance"] == 1.0
    assert client.post("/ask", json={"question": QUESTION, "cutoff": 2}).status_code == 422
    assert 'id="cutoff"' in client.get("/").text
    assert "renderCutoffSummary" in client.get("/static/app.js").text


def test_cutoff_cli(tmp_path, capsys) -> None:
    index_dir = tmp_path / "index"
    ingest_and_index(default_corpus_dir(), index_dir, embedder_name="hash")
    shared = ["--index", str(index_dir), "--embedder", "hash"]
    state = ["--recent", str(tmp_path / "r.json"), "--session", str(tmp_path / "s.json")]
    assert main(["ask", QUESTION, "--cutoff", *shared, *state]) == 0
    assert "cutoff: 0.65" in capsys.readouterr().out
    assert main(["ask", QUESTION, "--cutoff", "3", *shared, *state]) == 1
    questions = tmp_path / "q.json"
    questions.write_text(json.dumps([{"id": "1", "question": QUESTION,
                                      "gold_doc_ids": ["chunking"]}]))
    report = tmp_path / "report.json"
    args = ["eval", "--cutoff", "0.6", "--questions", str(questions), "--json", str(report)]
    assert main([*args, *shared]) == 0
    assert "Relevance cutoff" in capsys.readouterr().out
    assert json.loads(report.read_text())["cutoff"][1]["cutoff"] == 0.6
