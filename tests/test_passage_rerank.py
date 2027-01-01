import json

import pytest
from fastapi.testclient import TestClient

from citewell.api import app
from citewell.cli import main
from citewell.embeddings import HashingEmbedder
from citewell.evaluate import evaluate_passage_rerank, load_questions
from citewell.models import Chunk, Hit
from citewell.passage_rerank import RERANK_POOL, rerank_passages
from citewell.paths import default_corpus_dir
from citewell.retrieve import ingest_and_index, search

client = TestClient(app)
QUESTION = "What do the BM25 parameters k1 and b control?"


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    return ingest_and_index(
        default_corpus_dir(), tmp_path_factory.mktemp("index"), embedder_name="hash"
    )


def _hit(i: int, title: str, text: str) -> Hit:
    chunk = Chunk(chunk_id=f"d{i}::0", doc_id=f"d{i}", title=title, text=text, start=0,
                  end=len(text), ordinal=0)
    return Hit(chunk=chunk, score=1.0, rank=i + 1, source="hybrid")


def test_reranker_promotes_matching_passage() -> None:
    hits = [_hit(i, "Other", "Nothing relevant here. Filler text.") for i in range(14)]
    hits[3] = _hit(3, "Vector width", "The index stores vector width. Width must match.")
    ranked = rerank_passages("vector width", hits, [hit.chunk for hit in hits])
    assert ranked[0].chunk.doc_id == "d3"
    assert ranked[0].source == "hybrid+passage"
    assert ranked[RERANK_POOL:] == hits[RERANK_POOL:]
    assert rerank_passages("vector", [], []) == []


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_reranker_runs_in_every_mode(index, mode) -> None:
    hits = search(index, QUESTION, HashingEmbedder(), k=3, mode=mode, passage_rerank=True)
    assert hits and all(hit.source == f"{mode}+passage" for hit in hits)


def test_reranker_improves_mrr_on_eval(index) -> None:
    rows = evaluate_passage_rerank(index, HashingEmbedder(), load_questions())
    off, on = rows[0], rows[1]
    assert on["mrr"] > off["mrr"]
    assert on["recall_at_k"] >= off["recall_at_k"]
    assert on["abstain_accuracy"] >= off["abstain_accuracy"]


def test_reranker_api_and_ui() -> None:
    body = client.post("/ask", json={"question": QUESTION, "passage_rerank": True}).json()
    assert body["retrieval"]["passage_rerank"] is True
    assert body["citations"][0]["doc_id"] == "bm25"
    assert 'id="passage-rerank"' in client.get("/").text
    assert "passage_rerank" in client.get("/static/app.js").text


def test_reranker_cli(tmp_path, capsys) -> None:
    index_dir = tmp_path / "index"
    ingest_and_index(default_corpus_dir(), index_dir, embedder_name="hash")
    shared = ["--index", str(index_dir), "--embedder", "hash", "--passage-rerank"]
    state = ["--recent", str(tmp_path / "r.json"), "--session", str(tmp_path / "s.json")]
    assert main(["ask", QUESTION, *shared, *state]) == 0
    assert "source=hybrid+passage" in capsys.readouterr().out
    questions = tmp_path / "q.json"
    questions.write_text(json.dumps([{"id": "1", "question": QUESTION,
                                      "gold_doc_ids": ["bm25"]}]))
    assert main(["eval", "--questions", str(questions), *shared]) == 0
    assert "Passage reranker" in capsys.readouterr().out
