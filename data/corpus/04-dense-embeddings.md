---
id: dense-embeddings
title: Dense embeddings for paraphrase match
tags: [retrieval, dense]
collection: retrieval
---

A dense retriever maps each chunk and each query to a vector. Relevance is cosine similarity, or equivalently a dot product after L2 normalization. The default encoder in citewell is `sentence-transformers/all-MiniLM-L6-v2`, a small CPU-friendly model that produces 384-dimensional vectors. It is not the strongest encoder available, but it is small enough to run on a laptop without a GPU.

Dense search helps when a user paraphrases. "Score the first relevant hit" can land near a passage about mean reciprocal rank even if the query never says MRR. The cost is the opposite failure: a rare identifier or a product code may sit far from its passage if the encoder never saw that token in training.

citewell stores chunk vectors in a NumPy matrix and scores queries with a matrix-vector product. That is enough for a handbook of a few dozen chunks. FAISS would matter at larger scale; it is not required for this corpus. Vectors are L2-normalized at ingest so cosine similarity is a simple dot product at query time.

Unit tests and CI must not download MiniLM. A deterministic hashing embedder fills the same interface: it hashes tokens into a fixed-width vector and L2-normalizes the result. Hashing is not a substitute for MiniLM in a demo, but it lets ranking, fusion, and API tests run offline. The CLI can select either encoder with a flag.
