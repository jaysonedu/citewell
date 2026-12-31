# Design notes

citewell is a small hybrid RAG system: ingest a local corpus, retrieve with BM25 and dense vectors, optionally rerank, and answer with citations.

## Chunking and metadata

Each markdown note carries YAML front matter with a stable `id` and a human `title`. The loader strips that header and windows the body by whitespace tokens. Window `size` and `overlap` are configurable. Overlap repeats trailing tokens so a sentence that sits on a boundary still appears intact in at least one chunk.

Every chunk stores `doc_id`, `title`, ordinal, and character `start`/`end` offsets in the original body. Chunk ids are `doc_id::ordinal`. Ingest writes `chunks.jsonl` and a manifest so later stages never re-parse the corpus unless the operator rebuilds.

## Hybrid fusion

BM25 and dense retrieval run independently. Reciprocal Rank Fusion will combine the two ranked lists. Details land with the retrieval pull request.

## Optional rerank

A cross-encoder may rescore the hybrid candidate pool when the model is available. Tests must pass without it.

## Citation policy

Every answer returns citations to retrieved chunks: document id, title, chunk id, and a quoted snippet.

## Evaluation

The eval set stores questions with gold document ids. Reported metrics are Recall@k, MRR, and citation hit rate.
