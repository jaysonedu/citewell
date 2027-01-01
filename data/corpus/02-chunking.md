---
id: chunking
title: Chunking with overlap and source spans
tags: [indexing, chunking]
collection: indexing
---

Retrievers score passages, not entire manuals. Chunking splits each document into windows that are long enough to carry an argument and short enough to rank. citewell uses a word window with configurable size and overlap. Size is the maximum number of tokens in a chunk. Overlap is how many tokens from the previous window are repeated at the start of the next one.

Overlap exists because answers often sit on a boundary. A definition that begins at the end of one window and finishes at the start of the next would otherwise be split, and neither half would look relevant. A modest overlap, often twenty to forty percent of the window, keeps those boundary sentences intact in at least one chunk.

Every chunk stores source metadata: the document id, the document title, the chunk ordinal, and the character start and end offsets in the original body. Those offsets let an answer quote a snippet and still point a reader at the right place in the source note. Chunk ids are stable strings of the form `doc_id::ordinal`, so evaluation and the UI can refer to the same passage after a rebuild.

Chunking should not invent text. Front matter is stripped before the body is windowed. Empty documents are skipped. If a document is shorter than the window, it becomes a single chunk with span covering the whole body. Changing size or overlap requires a fresh ingest, because the index is built from the chunk table rather than from raw files.
