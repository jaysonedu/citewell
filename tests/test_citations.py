from pathlib import Path

from citewell.answer import answer_question, supporting_snippet
from citewell.citations import format_citation, format_citations
from citewell.embeddings import HashingEmbedder
from citewell.models import Citation
from citewell.paths import default_corpus_dir
from citewell.retrieve import ingest_and_index


def test_format_citation_includes_title_and_snippet() -> None:
    citation = Citation(
        doc_id="bm25",
        title="Sparse retrieval with BM25",
        chunk_id="bm25::0",
        snippet="BM25 is a bag-of-words ranking function.",
        start=0,
        end=40,
    )
    rendered = format_citation(citation, 1)
    assert "Sparse retrieval with BM25" in rendered
    assert "bm25::0" in rendered
    assert "bag-of-words" in rendered
    assert format_citations([]) == "No citations."


def test_supporting_snippet_quotes_source_sentence() -> None:
    text = (
        "Overlap exists because answers often sit on a boundary. "
        "The weather is unrelated. "
        "Chunk ids are stable strings."
    )
    snippet = supporting_snippet(text, "Why does chunking use overlap?")
    assert "Overlap exists" in snippet
    assert "weather" not in snippet


def test_answer_always_returns_citations_for_hits(tmp_path: Path) -> None:
    index = ingest_and_index(default_corpus_dir(), tmp_path, embedder_name="hash")
    result = answer_question(
        index,
        "What fields must every citation include?",
        HashingEmbedder(),
        k=4,
    )
    assert result.hits
    assert result.citations
    assert len(result.citations) == len(result.hits)
    assert all(citation.snippet for citation in result.citations)
    assert all(citation.title and citation.doc_id for citation in result.citations)
    cited_ids = {citation.chunk_id for citation in result.citations}
    hit_ids = {hit.chunk.chunk_id for hit in result.hits}
    assert cited_ids == hit_ids
