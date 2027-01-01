---
id: citations
title: Citation policy for grounded answers
tags: [citations]
collection: evidence
---

Every citewell answer returns citations. A citation names the document id, the document title, the chunk id, and a quoted snippet taken from the retrieved text. The snippet is a supporting sentence or a short window around the query terms, not a paraphrase invented by the generator. If retrieval returns nothing, the answer says so and the citation list is empty.

The default generator is extractive. It selects sentences from the top chunks that share terms with the question, stitches a short answer, and attaches the chunks those sentences came from. No OpenAI key is required. An optional local generator may rewrite the same evidence later, but it may not drop citations or cite a chunk that retrieval did not return.

Citation hit rate measures whether at least one returned citation points at a gold document for the question. A fluent answer with citations to the wrong notes is a miss. The UI shows citation cards with the title and the quoted snippet so a reader can check the claim without opening the index files.

The policy is conservative on purpose. citewell would rather quote a handbook sentence and cite it than produce a smoother paragraph with no source. Limitations belong in the answer when the retrieved passages only partly cover the question.
