---
id: evaluation
title: Evaluating retrieval and citations
tags: [evaluation]
collection: evidence
---

A retrieval eval set is a list of questions, each with one or more gold document ids. After retrieval, Recall@k is the fraction of questions for which at least one gold document appears in the top `k` chunks. Mean reciprocal rank, or MRR, averages `1 / rank` of the first gold document, and contributes zero if no gold document appears. Citation hit rate is the fraction of answered questions whose citation list includes a gold document id.

These metrics answer different questions. Recall@k asks whether the gold note was retrieved at all. MRR asks how high the first gold note ranked. Citation hit rate asks whether the answer actually pointed at that note. A system can retrieve well and still cite poorly if the generator ignores the top chunks.

citewell ships about two dozen questions written against this handbook. The eval command prints Recall@k, MRR, and citation hit rate. Because MiniLM may not be downloaded in every environment, the same command can run with the hashing embedder. Numbers from the hashing embedder must be labeled as such. A second command with MiniLM is the one to quote for the dense and hybrid rows when the model is available.

Do not tune the eval questions after seeing scores without saying so. The point of the table in the README is to show a real run, including the encoder, the value of `k`, and whether rerank was enabled.
