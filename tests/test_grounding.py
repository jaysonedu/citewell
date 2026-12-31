from pathlib import Path

from citewell.answer import answer_question
from citewell.embeddings import HashingEmbedder
from citewell.grounding import group_sources, snippet_is_grounded, unique_passages
from citewell.models import Citation
from citewell.paths import default_corpus_dir
from citewell.retrieve import ingest_and_index


def _citation(doc_id: str, snippet: str, ordinal: int = 0) -> Citation:
    return Citation(
        doc_id=doc_id,
        title=doc_id.title(),
        chunk_id=f"{doc_id}::{ordinal}",
        snippet=snippet,
        start=0,
        end=len(snippet),
    )


def test_snippet_grounding_requires_source_sentences() -> None:
    chunk = "Overlap exists because answers often sit on a boundary. Chunk ids stay stable."
    assert snippet_is_grounded("Overlap exists because answers often sit on a boundary.", chunk)
    assert not snippet_is_grounded("The capital of France is Paris.", chunk)


def test_unique_passages_drop_repeated_snippets() -> None:
    citations = [
        _citation("chunking", "Overlap exists because answers often sit on a boundary."),
        _citation("chunking", "Overlap exists because answers often sit on a boundary.", ordinal=1),
        _citation("bm25", "BM25 rewards rare query terms."),
    ]
    unique = unique_passages(citations)
    assert [item.doc_id for item in unique] == ["chunking", "bm25"]


def test_group_sources_keeps_document_order() -> None:
    citations = [
        _citation("chunking", "Overlap keeps a boundary sentence."),
        _citation("bm25", "BM25 rewards rare terms."),
        _citation("chunking", "Windows store character offsets.", ordinal=1),
    ]
    sources = group_sources(citations)
    assert [item["doc_id"] for item in sources] == ["chunking", "bm25"]
    assert sources[0]["citation_indexes"] == [1, 3]
    assert sources[0]["chunk_ids"] == ["chunking::0", "chunking::1"]


def test_answer_quotes_are_grounded_and_grouped(tmp_path: Path) -> None:
    index = ingest_and_index(default_corpus_dir(), tmp_path, embedder_name="hash")
    result = answer_question(
        index,
        "Why does chunking use overlap?",
        HashingEmbedder(),
        k=4,
    )
    assert not result.abstained
    assert result.grounded
    assert result.sources
    hit_text = {hit.chunk.chunk_id: hit.chunk.text for hit in result.hits}
    for citation in result.citations:
        assert snippet_is_grounded(citation.snippet, hit_text[citation.chunk_id])
    assert result.answer.startswith("Supported by ")
    payload = result.to_dict()
    assert payload["grounded"] is True
    assert payload["sources"]
