from citewell.bm25 import BM25Index
from citewell.models import Chunk
from citewell.tokenize import tokenize


def _chunk(chunk_id: str, text: str) -> Chunk:
    doc_id = chunk_id.split("::")[0]
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        title=doc_id,
        text=text,
        start=0,
        end=len(text),
        ordinal=0,
    )


def test_tokenize_keeps_metric_names() -> None:
    assert tokenize("BM25 and nDCG@10") == ["bm25", "and", "ndcg", "10"]


def test_bm25_ranks_rare_term_match_first() -> None:
    chunks = [
        _chunk("alpha::0", "Hybrid fusion combines ranked lists with reciprocal ranks."),
        _chunk("beta::0", "The weather is mild and the notes are short."),
        _chunk("gamma::0", "Mean reciprocal rank scores the first relevant hit."),
    ]
    index = BM25Index(chunks)
    ranked = index.search("mean reciprocal rank", k=3)
    assert ranked
    assert chunks[ranked[0][0]].doc_id == "gamma"
    assert ranked[0][1] > ranked[-1][1]


def test_bm25_returns_empty_for_unknown_terms() -> None:
    chunks = [_chunk("alpha::0", "Chunk windows overlap on purpose.")]
    index = BM25Index(chunks)
    assert index.search("zyzzyva quokka", k=3) == []
