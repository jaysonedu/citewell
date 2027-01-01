---
id: indexing
title: Building a local chunk index
tags: [indexing]
collection: indexing
---

Ingest is the offline step that turns markdown notes into a searchable index. The loader reads every `.md` file in the corpus directory, parses YAML front matter for `id` and `title`, and keeps the remaining body as document text. Files without an id fall back to the filename stem. The chunker then writes a chunk table with text and source spans.

From that table the indexer builds two structures. The BM25 index stores document frequencies, chunk lengths, and term counts. The dense index stores one embedding row per chunk, in the same order as the chunk table. Both structures, plus the chunk metadata, are saved under a local index directory so `ask` and `eval` do not re-read the corpus on every query.

A rebuild is required after the corpus, chunk size, overlap, or encoder changes. Mixing MiniLM vectors with hashing query vectors would produce nonsense scores, so the index records the encoder name and the vector width. Query-time code refuses to search an index whose encoder does not match the active embedder.

The sample corpus is small on purpose. A reviewer should be able to ingest it in seconds on CPU, inspect the chunk file, and ask a question without standing up a vector database. Persistence is a convenience, not a distributed system.
