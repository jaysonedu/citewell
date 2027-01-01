---
id: hybrid-fusion
title: Hybrid fusion of BM25 and dense ranks
tags: [retrieval, ranking]
collection: ranking
---

Hybrid retrieval runs BM25 and dense search independently, then fuses the two ranked lists. citewell uses Reciprocal Rank Fusion. For a chunk `c`, the fused score is the sum of `1 / (k + rank_i(c))` over each retriever `i` that returned `c`. The constant `k` is 60 by default. A chunk that ranks well on both lists rises. A chunk that only one retriever found can still appear if that retriever ranked it near the top.

RRF is preferred here over a weighted sum of raw scores because BM25 scores and cosine similarities live on different scales. Rank fusion only needs the order of each list. That keeps the default pipeline stable when the encoder changes from MiniLM to the hashing embedder.

Each retriever first returns a candidate pool larger than the final `k`, typically three to five times `k`. Fusion then keeps the top `k` unique chunks. If a chunk is missing from one list, it simply receives no reciprocal-rank term from that list. Ties break by chunk id so results are deterministic.

Hybrid fusion is not a guarantee of better answers. If both retrievers miss the gold document, fusion cannot invent it. Evaluation should report BM25-only, dense-only, and hybrid Recall@k so a reviewer can see whether fusion actually helped on this corpus.
