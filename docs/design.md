# Design notes

citewell is a small hybrid RAG system: ingest a local corpus, retrieve with BM25 and dense vectors, optionally rerank, and answer with citations.

This document will cover:

- Chunking and metadata
- Hybrid fusion
- Optional cross-encoder rerank
- Citation policy
- Evaluation

Implementation details land with the retrieval and answering pull requests.
