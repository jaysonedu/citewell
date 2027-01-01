---
id: local-rag
title: Running a local RAG loop on CPU
tags: [serving]
collection: serving
---

A local RAG loop has four commands: ingest the corpus, ask a question, evaluate retrieval, and serve the API with the reading-room UI. All four run on CPU. The default extractive answerer needs no generator weights. MiniLM is the default dense encoder when `sentence-transformers` is installed; otherwise the hashing embedder keeps the loop usable, with a clear warning.

Docker Compose packages the API and the static UI so a reviewer can start the service without installing Node. The container still needs the index, either baked in after ingest or built at startup from the bundled corpus. Health checks report whether an index is loaded.

The reading-room UI is a single page: a question box, an answer panel, and citation cards with document title and quoted snippet. Empty and error states are part of the design. A blank result should say that nothing was retrieved, not show a decorative placeholder.

This handbook is the sample corpus. It is original notes on retrieval, ranking, and evaluation, written so the system can cite itself. It is not a substitute for a production knowledge base. The point of the project is the loop: chunk with metadata, retrieve with two signals, answer with citations, and measure whether those citations hit the gold notes.
