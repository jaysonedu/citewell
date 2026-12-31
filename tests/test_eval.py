from pathlib import Path

from citewell.embeddings import HashingEmbedder
from citewell.evaluate import (
    answerable_questions,
    build_eval_report,
    citation_hit,
    evaluate_abstain,
    evaluate_retriever,
    load_questions,
    mrr_score,
    recall_at_k,
    run_eval,
    unanswerable_questions,
    write_eval_report,
)
from citewell.paths import default_corpus_dir, default_eval_path
from citewell.retrieve import ingest_and_index


def test_eval_set_has_gold_doc_ids() -> None:
    questions = load_questions(default_eval_path())
    answerable = answerable_questions(questions)
    unanswerable = unanswerable_questions(questions)
    paraphrases = [item for item in questions if item.split == "paraphrase"]
    assert 20 <= len(answerable) <= 50
    assert len(paraphrases) >= 6
    assert len(unanswerable) >= 4
    for item in answerable:
        assert item.question
        assert item.gold_doc_ids
    for item in unanswerable:
        assert item.question
        assert item.gold_doc_ids == []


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
    questions = load_questions()
    assert hybrid.n == len(answerable_questions(questions))


def test_abstain_eval_reports_unanswerable_accuracy(tmp_path: Path) -> None:
    index = ingest_and_index(default_corpus_dir(), tmp_path, embedder_name="hash")
    questions = load_questions()
    row = evaluate_abstain(index, HashingEmbedder(), questions, k=5)
    assert row.n_unanswerable >= 4
    assert row.n_answerable >= 20
    assert 0.0 <= row.accuracy <= 1.0
    assert 0.0 <= row.unanswerable_abstain_rate <= 1.0
    assert 0.0 <= row.answerable_answer_rate <= 1.0


def test_eval_report_includes_splits_traces_and_faithfulness(tmp_path: Path) -> None:
    index = ingest_and_index(default_corpus_dir(), tmp_path, embedder_name="hash")
    questions = load_questions()
    report = build_eval_report(index, HashingEmbedder(), questions, k=5)
    traces = report["traces"]
    assert isinstance(traces, list)
    assert len(traces) == len(questions)
    assert report["faithfulness"] == 1.0
    splits = {row["split"] for row in report["splits"]}
    assert splits == {"handbook", "paraphrase"}
    handbook = evaluate_retriever(
        index, HashingEmbedder(), questions, mode="hybrid", k=5, split="handbook"
    )
    paraphrase = evaluate_retriever(
        index, HashingEmbedder(), questions, mode="hybrid", k=5, split="paraphrase"
    )
    assert handbook.n >= 20
    assert paraphrase.n >= 6
    out = tmp_path / "eval-report.json"
    write_eval_report(report, out)
    assert out.is_file()
    assert '"faithfulness"' in out.read_text(encoding="utf-8")
