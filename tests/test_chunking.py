from pathlib import Path

import pytest

from citewell.chunking import chunk_corpus, chunk_document, tokenize_spans
from citewell.corpus import load_corpus, load_document, parse_front_matter
from citewell.ingest import ingest_corpus, read_chunks
from citewell.models import Document
from citewell.paths import default_corpus_dir


def test_parse_front_matter_reads_id_and_title() -> None:
    meta, body = parse_front_matter("---\nid: demo\ntitle: Demo note\n---\n\nHello world.\n")
    assert meta["id"] == "demo"
    assert meta["title"] == "Demo note"
    assert body == "Hello world."


def test_short_document_is_a_single_chunk() -> None:
    document = Document(
        doc_id="short",
        title="Short",
        path="short.md",
        text="BM25 rewards rare query terms.",
    )
    chunks = chunk_document(document, size=120, overlap=30)
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "short::0"
    assert chunks[0].start == 0
    assert chunks[0].end == len(document.text)
    assert chunks[0].text == document.text


def test_overlap_repeats_boundary_tokens() -> None:
    words = [f"w{i:02d}" for i in range(20)]
    text = " ".join(words)
    document = Document(doc_id="win", title="Window", path="win.md", text=text)
    chunks = chunk_document(document, size=8, overlap=3)
    assert len(chunks) >= 2
    first_tokens = [token for token, _, _ in tokenize_spans(chunks[0].text)]
    second_tokens = [token for token, _, _ in tokenize_spans(chunks[1].text)]
    assert first_tokens[-3:] == second_tokens[:3]
    assert chunks[0].end > chunks[1].start
    assert chunks[1].ordinal == 1
    assert chunks[1].doc_id == "win"
    assert chunks[1].title == "Window"


def test_invalid_overlap_raises() -> None:
    document = Document(doc_id="x", title="X", path="x.md", text="one two three")
    with pytest.raises(ValueError, match="overlap"):
        chunk_document(document, size=4, overlap=4)


def test_bundled_corpus_loads_with_metadata() -> None:
    documents = load_corpus(default_corpus_dir())
    assert 8 <= len(documents) <= 15
    ids = {doc.doc_id for doc in documents}
    assert "bm25" in ids
    assert "citations" in ids
    for doc in documents:
        assert doc.title
        assert doc.text
        loaded = load_document(Path(doc.path))
        assert loaded.doc_id == doc.doc_id


def test_ingest_writes_chunk_table(tmp_path: Path) -> None:
    documents, chunks = ingest_corpus(
        default_corpus_dir(),
        tmp_path,
        size=80,
        overlap=20,
    )
    assert len(documents) >= 8
    assert len(chunks) >= len(documents)
    stored = read_chunks(tmp_path / "chunks.jsonl")
    assert [chunk.chunk_id for chunk in stored] == [chunk.chunk_id for chunk in chunks]
    assert all(chunk.title and chunk.doc_id for chunk in stored)
    rebuilt = chunk_corpus(documents, size=80, overlap=20)
    assert len(rebuilt) == len(chunks)
