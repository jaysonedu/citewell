# Design notes

citewell is a small hybrid RAG system: ingest a local corpus, retrieve with BM25 and dense vectors, optionally rerank, and answer with citations.

## Chunking and metadata

Each markdown note carries YAML front matter with a stable `id`, a human `title`, optional tags, and an optional named `collection`. The loader strips that header and windows the body by whitespace tokens. Collection filters restrict catalog listings and retrieval to the matching document ids after scoring. They do not rebuild vectors, and the query encoder stays aligned with the persisted index. Window `size` and `overlap` are configurable. Overlap repeats trailing tokens so a sentence that sits on a boundary still appears intact in at least one chunk.

Every chunk stores `doc_id`, `title`, ordinal, and character `start`/`end` offsets in the original body. Chunk ids are `doc_id::ordinal`. When a window would end mid-sentence, the chunker may extend a short distance to the next sentence boundary so citations can quote a complete sentence. Ingest writes `chunks.jsonl` and a manifest so later stages never re-parse the corpus unless the operator rebuilds.

The manifest records a SHA-256 digest for each note and a fingerprint of the whole corpus. `citewell catalog`, `citewell show`, and `citewell validate` inspect that table. `GET /catalog` and `GET /documents/{doc_id}` expose the same records to the reading room. `GET /catalog-export` and `citewell catalog --export` write those titles, tags, collections, and hashes as markdown, JSON, or text. Catalog export does not rebuild the index or change the query encoder. If the live corpus fingerprint disagrees with the manifest, the index is stale and `serve` rebuilds it with the active query encoder.

Serving splits liveness from readiness. `/live` only proves the process is up. `/ready` loads the runtime, rebuilds on encoder mismatch or a stale corpus, and returns 503 unless the query encoder matches the persisted index. Every response carries `X-Request-Id`. `citewell status` prints the same alignment check for the CLI.

The reading room loads holdings from `/catalog`, opens a source note from `/documents/{doc_id}`, and lists retrieval hits with BM25, dense, and fused scores. Citation cards and inspector rows jump to the same reader. `GET /documents/{doc_id}/search` and `citewell show DOC_ID --search QUERY` find matching passages inside that one note and do not rebuild vectors. The query encoder stays aligned with the persisted index. Recent lookups stay in session storage so a reviewer can replay a question without retyping it. Saved queries are stored in `.citewell/saved-queries.json` and exposed by `GET /saved-queries`, `POST /saved-queries`, `DELETE /saved-queries/{query_id}`, and `citewell saved`. Saving the same question, mode, and `k` returns the existing record. Passage bookmarks store a document id, snippet, and optional character span in `.citewell/bookmarks.json`. `GET /bookmarks`, `POST /bookmarks`, `DELETE /bookmarks/{bookmark_id}`, and `citewell bookmarks` reopen a saved passage in the source reader. Bookmarking does not rebuild vectors.

Citation copy returns clipboard text for one card or for every citation on the current answer. `POST /citation-copy` and `citewell copy` share that formatter. The reading session keeps a citation style of `card`, `apa`, `mla`, or `chicago`. `GET /citation-style`, `PUT /citation-style`, and `citewell citation-style` store that choice. Clearing the session restores the card style. Citation style does not rebuild vectors. Answer feedback stores a helpful or not-helpful mark for a question in `.citewell/answer-feedback.json`. `GET /answer-feedback`, `PUT /answer-feedback`, and `citewell feedback` keep that mark, and `/ask` returns it when the same question is reopened. Feedback does not rebuild vectors. A personal source note is stored per document id in `.citewell/source-notes.json`. `GET /source-notes`, `GET /source-notes/{doc_id}`, `PUT /source-notes`, `DELETE /source-notes/{doc_id}`, and `citewell notes` keep that note, and `GET /documents/{doc_id}` returns it when the source is reopened. Source notes do not rebuild vectors. `GET /documents/{doc_id}/related` and `citewell related DOC_ID` search the persisted index with the open note's title and opening words, exclude that note, and return other sources. Related lookup does not rebuild vectors. The query encoder stays aligned with the persisted index. `GET /documents/{doc_id}/outline` and `citewell show DOC_ID --outline` return a reading outline. Markdown headings become sections when the note has them; otherwise each paragraph is a section with character start and end offsets so the reader can jump to it. Outline lookup does not rebuild vectors. `/ask` and `POST /bibliography` attach a bibliography of sources cited in the current answer. `citewell bibliography QUESTION` prints that list. An abstain answer has an empty bibliography. Bibliography lookup uses the persisted index and does not rebuild vectors. Citation export turns an answer payload into markdown, JSON, or plain text. `POST /export` and `citewell export` rerun the lookup, then write the question, answer, and quoted citations. An abstain export says that no citations were returned.

Document upload accepts a markdown note whose front matter includes a stable `id`. The filename must be a simple `*.md` name. citewell rejects a duplicate filename or document id unless `replace` is set, writes the note into the corpus directory, and rebuilds the hybrid index with the active query encoder. `POST /documents` and `citewell upload` share that path.

Document replace rewrites an existing note by id. The replacement front matter must keep that id. citewell writes the note, rebuilds the hybrid index with the active query encoder, and leaves `/ready` aligned. `PUT /documents/{doc_id}` and `citewell replace` share that path.

Reading-room defaults live in `.citewell/settings.json`: retrieval mode, `k`, `max_per_doc`, and whether rerank starts checked. `GET /settings`, `PUT /settings`, and `citewell settings` read or replace that file. The reading room applies the saved defaults to the question form and sends `max_per_doc` with each lookup.

## Sparse and dense indexes

BM25 uses `k1 = 1.5` and `b = 0.75`. Tokenization lowercases, keeps alphanumeric tokens of length at least two, and does not stem. Dense vectors are L2-normalized and scored with a NumPy dot product. The default encoder is `sentence-transformers/all-MiniLM-L6-v2`. Tests and offline CI use a signed hashing embedder with the same interface. The index records the encoder name so a MiniLM matrix cannot be queried with hashing vectors.

## Hybrid fusion

BM25 and dense retrieval each return a candidate pool. Reciprocal Rank Fusion scores a chunk as the sum of `1 / (k + rank)` over the lists that contain it, with `k = 60`. Rank fusion avoids mixing BM25 scores with cosine similarities. Ties break by chunk id.

Query-time inspection keeps the per-signal ranks and scores on every hit: BM25 rank and score, dense rank and cosine, and the fused RRF score. `/ask` and `/search` return those fields along with the retrieval mode, `k`, and encoder name so a reviewer can see why a chunk ranked where it did. Callers may also restrict retrieval to BM25-only or dense-only.

After ranking, citewell diversifies the candidate pool. Each document may contribute at most `max_per_doc` chunks, default 2. Overlapping windows from the same note whose token Jaccard is at least 0.86 are treated as near-duplicates and deferred. If the cap would return fewer than `k` hits, deferred chunks backfill in rank order. This keeps one handbook note from occupying every citation card.

## Optional rerank

If rerank is requested and `cross-encoder/ms-marco-MiniLM-L-6-v2` can be loaded, the hybrid pool is rescored jointly. If the model is missing, the hybrid order stands. Tests pass without the cross-encoder.

## Offline passage reranker

`passage_rerank` rescores the first 12 candidates before diversification in any mode. Weights: original position 0.25, passage coverage 0.25, best two-sentence window 0.25, title coverage 0.15, whole-document coverage 0.10. Coverage uses stemmed content terms weighted by IDF from the indexed chunks, so no vectors are rebuilt. Rescored hits carry a `+passage` source suffix.

## Citation policy

The answerer retrieves first and never searches the raw corpus on its own. Each hit becomes a citation with document id, title, chunk id, character span, and a quoted snippet. The snippet is one or two sentences from that chunk, chosen by token overlap with the question. If retrieval is empty, the answer says so and the citation list is empty. A non-empty hit list with no citations is treated as a bug.

If content-term coverage of the retrieved passages is below `0.34`, citewell abstains. Coverage is the fraction of non-stopword query tokens that appear in the top hits. The threshold was set on the hashing index so handbook questions still answer and off-topic questions do not receive forced citations. An abstain response keeps retrieval hits for inspection and returns an empty citation list.

The default generator is extractive. It does not need an API key. Any later rewrite must keep the same citation list.

Each quoted sentence must appear in the cited chunk. The answer lead names the supporting document titles, then quotes unique snippets so a repeated overlap window is not printed twice. The payload also groups citations by document in `sources`.

## Relevance cutoff

`cutoff` on `answer_question` trims the retrieved list after the abstain decision. Each passage gets a score from BM25 (0.40) and dense similarity (0.30), both relative to the best in the list, plus IDF-weighted coverage of the question in the passage (0.15) and its title (0.15). Passages below `cutoff` times the best score are dropped and reported under `retrieval.dropped`. `citewell eval --cutoff` measures the effect.

## Evaluation

`data/eval/questions.json` stores questions with gold document ids. Recall@k is 1 if any gold document appears in the top `k` unique retrieved documents. MRR uses the rank of the first gold document and is 0 on a miss. Citation hit rate is 1 if any returned citation names a gold document. The eval command reports BM25-only, dense-only, and hybrid rows on the answerable split, and labels the encoder.

The eval file also includes paraphrase questions that avoid handbook wording, plus unanswerable questions with empty gold ids. Answerable Recall@k and MRR are reported separately from abstain accuracy. Abstain accuracy counts a correct answer on an answerable question and a correct abstain on an unanswerable question.

`citewell eval` also prints handbook and paraphrase hybrid rows, plus a faithfulness rate: the fraction of answered questions whose quoted sentences appear in the cited chunks. `--json PATH` writes per-question traces with retrieved document ids, citation ids, coverage, latency, and abstain state.

## Ablation

`citewell ablate` and `GET /ablation` evaluate each configuration through `answer_question` on the persisted index, so citation and abstain metrics exist for every mode. The hybrid baseline is always included. The best configuration is the one with the highest MRR, with citation precision breaking ties.

## Unanswered questions

`/ask` and `citewell ask` log abstentions in `.citewell/unanswered.json`, up to 100 distinct questions. Repeats that differ only in case or punctuation raise the count. Each entry keeps coverage, the reason, question terms absent from the retrieved passages, and the closest note. A later successful answer to the same question removes it. Export and bibliography lookups do not add to the count.
