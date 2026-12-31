"""Optional cross-encoder rerank. Missing models leave order unchanged."""

from __future__ import annotations

from citewell.models import Chunk

DEFAULT_CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    def __init__(self, model_name: str = DEFAULT_CROSS_ENCODER) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError(
                "Cross-encoder rerank requires sentence-transformers. "
                'Install with: pip install -e ".[ml]"'
            ) from exc
        self.model_name = model_name
        self._model = CrossEncoder(model_name, device="cpu")

    def rerank(self, query: str, chunks: list[Chunk]) -> list[tuple[Chunk, float]]:
        if not chunks:
            return []
        pairs = [(query, chunk.text) for chunk in chunks]
        scores = self._model.predict(pairs)
        ranked = sorted(
            zip(chunks, scores, strict=True),
            key=lambda item: (-float(item[1]), item[0].chunk_id),
        )
        return [(chunk, float(score)) for chunk, score in ranked]


def rerank_available() -> bool:
    """True when the optional ML extra can be imported. Does not load weights."""
    import importlib.util

    return importlib.util.find_spec("sentence_transformers") is not None


def try_reranker(enabled: bool) -> CrossEncoderReranker | None:
    if not enabled:
        return None
    try:
        return CrossEncoderReranker()
    except Exception:
        return None
