import json

import pytest
from fastapi.testclient import TestClient

from citewell.ablation import CONFIGS, format_ablation, run_ablation, select_configs
from citewell.api import app
from citewell.cli import main
from citewell.embeddings import HashingEmbedder
from citewell.evaluate import EvalQuestion, load_questions
from citewell.paths import default_corpus_dir
from citewell.retrieve import ingest_and_index

client = TestClient(app)
SAMPLE = [
    EvalQuestion("1", "Why does chunking use overlap?", ["chunking"]),
    EvalQuestion("2", "What is the capital of France?", [], "unanswerable"),
]


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    return ingest_and_index(
        default_corpus_dir(), tmp_path_factory.mktemp("index"), embedder_name="hash"
    )


def test_select_configs_keeps_baseline_first() -> None:
    assert len(select_configs(None)) == len(CONFIGS)
    assert [c.name for c in select_configs(["bm25", "hybrid", "bm25"])] == ["hybrid", "bm25"]
    with pytest.raises(ValueError, match="Unknown config"):
        select_configs(["nope"])


def test_ablation_reports_deltas(index) -> None:
    report = run_ablation(index, HashingEmbedder(), load_questions(), configs=["cutoff"])
    base, cut = report["rows"]
    assert base["name"] == "hybrid" and base["delta"]["mrr"] == 0.0
    assert cut["delta"]["citation_precision"] == pytest.approx(
        cut["citation_precision"] - base["citation_precision"]
    )
    assert report["n_unanswerable"] == 6
    assert "| cutoff |" in format_ablation(report, markdown=True)
    assert "Best by MRR" in format_ablation(report)


def test_ablation_rejects_bad_input(index) -> None:
    with pytest.raises(ValueError):
        run_ablation(index, HashingEmbedder(), SAMPLE, k=0)
    with pytest.raises(ValueError):
        run_ablation(index, HashingEmbedder(), SAMPLE[1:])


def test_ablation_api_and_ui() -> None:
    body = client.get("/ablation", params={"k": 3, "config": ["rerank"]}).json()
    assert [row["name"] for row in body["rows"]] == ["hybrid", "rerank"]
    assert body["k"] == 3
    assert client.get("/ablation", params={"config": "nope"}).status_code == 400
    assert 'id="run-ablation"' in client.get("/").text
    assert "/ablation" in client.get("/static/app.js").text


def test_ablation_cli(tmp_path, capsys) -> None:
    index_dir = tmp_path / "index"
    ingest_and_index(default_corpus_dir(), index_dir, embedder_name="hash")
    questions = tmp_path / "q.json"
    questions.write_text(json.dumps([vars(item) for item in SAMPLE]))
    out = tmp_path / "out.json"
    args = ["ablate", "--index", str(index_dir), "--embedder", "hash"]
    assert main([*args, "--questions", str(questions), "--json", str(out)]) == 0
    assert "rerank+cutoff" in capsys.readouterr().out
    assert len(json.loads(out.read_text())["rows"]) == len(CONFIGS)
