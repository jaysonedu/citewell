"""Dense encoders: hashing for tests, MiniLM when installed."""

from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np

from citewell.tokenize import tokenize

HASH_ENCODER_NAME = "hashing-v1"
MINILM_ENCODER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_DIM = 384


class Embedder(Protocol):
    name: str
    dim: int

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return an (n, dim) float32 matrix of L2-normalized vectors."""


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (matrix / norms).astype(np.float32)


class HashingEmbedder:
    """Deterministic signed hashing encoder. No model download required."""

    def __init__(self, dim: int = DEFAULT_DIM) -> None:
        self.name = HASH_ENCODER_NAME
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                matrix[row, bucket] += sign
        return l2_normalize(matrix)


class MiniLMEmbedder:
    """CPU MiniLM encoder. Downloads weights on first use."""

    def __init__(self, model_name: str = MINILM_ENCODER_NAME) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:
            raise ImportError(
                "MiniLM requires a working sentence-transformers install. "
                'Install with: pip install -e ".[ml]"'
            ) from exc
        self.name = model_name
        self._model = SentenceTransformer(model_name, device="cpu")
        dim_fn = getattr(
            self._model,
            "get_embedding_dimension",
            self._model.get_sentence_embedding_dimension,
        )
        self.dim = int(dim_fn())

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


def get_embedder(name: str = "hash") -> Embedder:
    key = name.strip().lower()
    if key in {"hash", "hashing", HASH_ENCODER_NAME}:
        return HashingEmbedder()
    if key in {"minilm", "dense", MINILM_ENCODER_NAME}:
        return MiniLMEmbedder()
    raise ValueError(f"Unknown embedder: {name}")


def resolve_embedder(prefer_minilm: bool = True) -> Embedder:
    """Use MiniLM when the optional extra is installed, otherwise hashing."""
    if prefer_minilm:
        try:
            return MiniLMEmbedder()
        except Exception:
            return HashingEmbedder()
    return HashingEmbedder()
