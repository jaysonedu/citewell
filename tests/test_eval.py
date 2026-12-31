from pathlib import Path

from citewell.embeddings import HashingEmbedder
from citewell.evaluate import (
    citation_hit,
    load_questions,
    mrr_score,
    recall_at_k,
    run_eval,
)
from citewell.paths import default_corpus_dir, default_eval_path
from citewell.retrieve import ingest_and_index


def test_eval_set_has_gold_doc_ids() -> None:
    questions = load_questions(default_eval_path())
    assert 20 <= len(questions) <= 40
    for item in questions:
        assert item.question
        assert item.gold_doc_ids


def test_metric_helpers() -> None:
    gold = {"bm25"}
    assert recall_at_k(["chunking", "bm25", "citations"], gold, 2) == 1.0
    assert recall_at_k(["chunking", "citations"], gold, 2) == 0.0
    assert mrr_score(["chunking", "bm25"], gold) == 0.5
    assert mrr_score(["chunking"], gold) == 0.0
    assert citation_hit(["bm25", "citations"], gold) == 1.0
    assert citation_hit(["citations"], gold) == 0.0


def test_eval_harness_reports_three_modes(tmp_path: Path) -> None:
    index = ingest_and_index(default_corpus_dir(), tmp_path, embedder_name="hash")
    rows = run_eval(index, HashingEmbedder(), load_questions(), k=5)
    names = [row.name for row in rows]
    assert names == ["bm25", "dense", "hybrid"]
    hybrid = rows[2]
    assert hybrid.citation_hit_rate is not None
    assert 0.0 <= hybrid.recall_at_k <= 1.0
    assert 0.0 <= hybrid.mrr <= 1.0
    assert hybrid.n >= 20
