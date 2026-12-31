# Design notes

citewell is a small hybrid RAG system: ingest a local corpus, retrieve with BM25 and dense vectors, optionally rerank, and answer with citations.

## Chunking and metadata

Each markdown note carries YAML front matter with a stable `id` and a human `title`. The loader strips that header and windows the body by whitespace tokens. Window `size` and `overlap` are configurable. Overlap repeats trailing tokens so a sentence that sits on a boundary still appears intact in at least one chunk.

Every chunk stores `doc_id`, `title`, ordinal, and character `start`/`end` offsets in the original body. Chunk ids are `doc_id::ordinal`. Ingest writes `chunks.jsonl` and a manifest so later stages never re-parse the corpus unless the operator rebuilds.

## Sparse and dense indexes

BM25 uses `k1 = 1.5` and `b = 0.75`. Tokenization lowercases, keeps alphanumeric tokens of length at least two, and does not stem. Dense vectors are L2-normalized and scored with a NumPy dot product. The default encoder is `sentence-transformers/all-MiniLM-L6-v2`. Tests and offline CI use a signed hashing embedder with the same interface. The index records the encoder name so a MiniLM matrix cannot be queried with hashing vectors.

## Hybrid fusion

BM25 and dense retrieval each return a candidate pool. Reciprocal Rank Fusion scores a chunk as the sum of `1 / (k + rank)` over the lists that contain it, with `k = 60`. Rank fusion avoids mixing BM25 scores with cosine similarities. Ties break by chunk id.

## Optional rerank

If rerank is requested and `cross-encoder/ms-marco-MiniLM-L-6-v2` can be loaded, the hybrid pool is rescored jointly. If the model is missing, the hybrid order stands. Tests pass without the cross-encoder.

## Citation policy

Every answer returns citations to retrieved chunks: document id, title, chunk id, and a quoted snippet.

## Evaluation

The eval set stores questions with gold document ids. Reported metrics are Recall@k, MRR, and citation hit rate.
