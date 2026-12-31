from citewell.embeddings import (
    HASH_ENCODER_NAME,
    MINILM_ENCODER_NAME,
    HashingEmbedder,
    canonical_encoder_name,
    encoders_aligned,
    get_embedder,
)


def test_minilm_aliases_share_the_persisted_encoder_name() -> None:
    assert canonical_encoder_name("minilm") == MINILM_ENCODER_NAME
    assert canonical_encoder_name("all-MiniLM-L6-v2") == MINILM_ENCODER_NAME
    assert canonical_encoder_name(MINILM_ENCODER_NAME) == MINILM_ENCODER_NAME
    assert encoders_aligned("MiniLM", MINILM_ENCODER_NAME)
    assert encoders_aligned("all-minilm-l6-v2", MINILM_ENCODER_NAME)
    assert encoders_aligned(MINILM_ENCODER_NAME, "sentence-transformers/all-MiniLM-L6-v2")
    assert not encoders_aligned(HASH_ENCODER_NAME, MINILM_ENCODER_NAME)


def test_hashing_aliases_share_the_persisted_encoder_name() -> None:
    assert canonical_encoder_name("hash") == HASH_ENCODER_NAME
    assert canonical_encoder_name("hashing") == HASH_ENCODER_NAME
    assert encoders_aligned("hash", HASH_ENCODER_NAME)
    assert get_embedder(HASH_ENCODER_NAME).name == HASH_ENCODER_NAME
    assert get_embedder("hashing").name == HASH_ENCODER_NAME


def test_get_embedder_accepts_the_persisted_minilm_name(monkeypatch) -> None:
    class FakeMiniLM(HashingEmbedder):
        def __init__(self, model_name: str = MINILM_ENCODER_NAME) -> None:
            super().__init__()
            self.name = model_name

    monkeypatch.setattr("citewell.embeddings.MiniLMEmbedder", FakeMiniLM)
    embedder = get_embedder(MINILM_ENCODER_NAME)
    assert embedder.name == MINILM_ENCODER_NAME
    assert encoders_aligned(embedder.name, "all-MiniLM-L6-v2")
