---
id: query-handling
title: Handling questions at query time
tags: [retrieval, query]
collection: retrieval
---

At query time the question is tokenized for BM25 and embedded for dense search with the same encoder that built the index. Empty questions are rejected. Very short questions still run, but they often retrieve generic chunks, so the answer path should keep citations even when confidence is low.

The retriever returns a ranked list of chunks, each with a score, a rank, and the source metadata copied from ingest. The answerer never searches the raw corpus on its own. That constraint keeps citations aligned with retrieval: if a passage was not retrieved, it cannot appear as a source.

The CLI `ask` command prints the answer followed by citation cards. The HTTP API returns the same fields as JSON: `answer`, `citations`, and the retrieval hits used to build them. The UI is a thin reader over that payload. It does not invent extra sources.

Optional rerank, when enabled, sits between fusion and answering. The rest of the query path stays the same. Logging should record the question, the encoder, `k`, and the cited chunk ids, not secrets. There are no API keys in the default extractive path.
