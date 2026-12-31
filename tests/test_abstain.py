from pathlib import Path

from citewell.abstain import MIN_CONTENT_COVERAGE, content_coverage, should_abstain
from citewell.answer import answer_question
from citewell.embeddings import HashingEmbedder
from citewell.evaluate import load_questions, unanswerable_questions
from citewell.models import Chunk, Hit
from citewell.paths import default_corpus_dir, default_eval_path
from citewell.retrieve import ingest_and_index


def _hit(text: str) -> Hit:
    chunk = Chunk(
        chunk_id="demo::0",
        doc_id="demo",
        title="Demo",
        text=text,
        start=0,
        end=len(text),
        ordinal=0,
    )
    return Hit(chunk=chunk, score=1.0, rank=1, source="hybrid")


def test_coverage_threshold_is_documented() -> None:
    assert MIN_CONTENT_COVERAGE == 0.34


def test_off_topic_question_has_low_coverage() -> None:
    hits = [_hit("Hybrid fusion combines BM25 ranks with dense ranks.")]
    coverage = content_coverage("What is the capital of France?", hits)
    assert coverage < MIN_CONTENT_COVERAGE
    assert should_abstain("What is the capital of France?", hits)


def test_supported_question_clears_coverage_threshold() -> None:
    hits = [_hit("Overlap exists because answers often sit on a boundary.")]
    coverage = content_coverage("Why does chunking use overlap?", hits)
    assert coverage >= MIN_CONTENT_COVERAGE
    assert not should_abstain("Why does chunking use overlap?", hits)


def test_answerer_abstains_on_unanswerable_question(tmp_path: Path) -> None:
    index = ingest_and_index(default_corpus_dir(), tmp_path, embedder_name="hash")
    result = answer_question(
        index,
        "How do I bake sourdough bread at home?",
        HashingEmbedder(),
        k=4,
    )
    assert result.abstained
    assert result.citations == []
    assert result.abstain_reason == "low_coverage"
    assert "abstains" in result.answer.lower()


def test_answerer_still_cites_handbook_question(tmp_path: Path) -> None:
    index = ingest_and_index(default_corpus_dir(), tmp_path, embedder_name="hash")
    result = answer_question(
        index,
        "Why does chunking use overlap?",
        HashingEmbedder(),
        k=4,
    )
    assert not result.abstained
    assert result.citations
    assert result.coverage >= MIN_CONTENT_COVERAGE


def test_eval_set_includes_unanswerable_split() -> None:
    questions = load_questions(default_eval_path())
    unanswerable = unanswerable_questions(questions)
    assert len(unanswerable) >= 4
    assert all(item.gold_doc_ids == [] for item in unanswerable)
