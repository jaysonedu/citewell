---
id: failure-modes
title: Failure modes in hybrid RAG
tags: [evaluation, reliability]
collection: evidence
---

Hybrid RAG fails in recognizable ways. The gold document may never be chunked into a window that contains the answer, usually because the window is too small or the overlap is zero and the sentence sits on a boundary. BM25 may miss a paraphrase. Dense search may miss a rare metric name. Fusion may promote a chunk that both retrievers found for the wrong reason, such as a shared stop-word-like term that survived tokenization.

Citation failures are separate. The retriever can find the gold document while the answer quotes a neighboring chunk from another note. The generator can also drop citations entirely if the policy is not enforced in code. citewell treats a missing citation list on a non-empty retrieval as a bug, not as a style choice.

Evaluation can hide these failures if the gold labels are document ids but the answer cites the right document for the wrong sentence. Citation hit rate is necessary and still not sufficient. A careful reader should open the quoted snippet. The UI exists so that check is one glance, not a log dive.

Operational failures matter too. Searching a MiniLM index with hashing vectors, asking before ingest, or pointing the loader at an empty directory should produce a clear error. Silent empty answers make a demo look broken and a review impossible.
