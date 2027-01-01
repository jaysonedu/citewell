---
id: reranking
title: Optional cross-encoder reranking
tags: [ranking]
collection: ranking
---

A bi-encoder scores a query and a chunk independently, which is fast enough to search the whole corpus. A cross-encoder reads the query and the chunk together and produces a single relevance score. That joint pass is slower, so it is used only on a short candidate list after hybrid retrieval.

citewell treats reranking as optional. If a cross-encoder such as `cross-encoder/ms-marco-MiniLM-L-6-v2` is installed and requested, the top hybrid candidates are rescored and reordered. If the model is missing, or if the caller leaves rerank off, the hybrid order stands. Tests must pass without downloading a cross-encoder.

Rerank can repair cases where fusion promoted a loosely related chunk above a passage that actually answers the question. It can also hurt if the candidate pool never contained the gold chunk. For that reason the pipeline retrieves a wider pool, optionally reranks, and only then cuts to the final `k` citations.

The default demo path leaves rerank off so a first clone works on CPU without extra model downloads. A reviewer who already has the MiniLM cross-encoder can enable it from the CLI or the API. The citation policy does not change: whatever order the ranker produces, the answer still quotes retrieved chunks and names their sources.
