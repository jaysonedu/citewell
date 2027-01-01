---
id: why-retrieval
title: Why retrieval still matters
tags: [retrieval, citations]
collection: retrieval
---

A language model can write fluent paragraphs from parameters alone, but fluency is not the same as access to a private handbook, a lab notebook, or yesterday's incident report. Retrieval is the step that brings those pages into the prompt, or into an extractive answer, before any sentence is written.

The useful unit is not "the whole corpus." It is a short passage that a reader can check. If a system cannot name the document, the title, and the span that supported a claim, the claim is only as trustworthy as the model's memory. citewell treats retrieval as a citation problem first and a ranking problem second.

Two families of retrievers cover most practical needs. Sparse methods such as BM25 reward exact terms, rare identifiers, and quoted phrases. Dense methods embed a query and a passage into the same vector space so that paraphrases can match even when the wording differs. Neither family is complete. A query for "mean reciprocal rank" should hit a page that uses that phrase. A query for "how do we score the first relevant hit" should still find the same page.

Hybrid retrieval keeps both lists and fuses them. The rest of this handbook covers chunking, BM25, embeddings, fusion, optional reranking, citation policy, and evaluation. The sample questions in the eval set are written against these notes so a reviewer can ingest the corpus, ask a question, and inspect the cited spans.
