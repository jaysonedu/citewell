# citewell

[![CI](https://github.com/jaysonedu/citewell/actions/workflows/ci.yml/badge.svg)](https://github.com/jaysonedu/citewell/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Hybrid retrieval with citations. citewell chunks a small handbook, searches with BM25 and dense vectors, and answers by quoting the passages it used.

A reviewer can clone the repo, ingest the bundled corpus, ask a question, and inspect citation cards with document titles and quoted snippets. No OpenAI key is required. Everything runs on CPU.

![citewell architecture](docs/images/architecture.svg)

## Problem

Keyword search misses paraphrases. Dense search misses rare terms. Ungrounded generation invents sources. citewell keeps both retrievers, fuses their ranks, and requires every answer to cite retrieved chunks.

## Architecture

1. Load original markdown notes from `data/corpus/`, including optional front-matter tags and a named collection.
2. Chunk each note with configurable size and overlap, storing document id, title, and character spans.
3. Build a BM25 index and a NumPy matrix of dense vectors.
4. Retrieve with both signals and fuse ranks with Reciprocal Rank Fusion. Cap each note at two chunks and skip near-duplicate overlapping windows so one document cannot fill the top `k`.
5. Optionally rerank the candidate pool with a cross-encoder when that model is available.
6. Write an extractive answer that quotes supporting sentences, checks that those sentences appear in the cited chunks, and returns citation cards grouped by source document.

Ingest also writes a corpus fingerprint and per-document SHA-256 hashes. `citewell catalog` and `GET /catalog` report those hashes and mark the index stale when a note changes. `serve` rebuilds a stale index with the same encoder that the query path will use.

The default dense encoder is `sentence-transformers/all-MiniLM-L6-v2`. Unit tests and CI use a deterministic hashing embedder so they do not download models.

## Quick start

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,serve]"
pip install -e ".[ml]"   # optional MiniLM encoder

python -m citewell ingest --embedder hash
python -m citewell catalog
python -m citewell validate
python -m citewell ask --embedder hash "Why does chunking use overlap?"
python -m citewell eval --embedder hash
python -m citewell serve
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000).

### bash

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev,serve]"
pip install -e ".[ml]"   # optional MiniLM encoder

python -m citewell ingest --embedder hash
python -m citewell catalog
python -m citewell validate
python -m citewell ask --embedder hash "Why does chunking use overlap?"
python -m citewell eval --embedder hash
python -m citewell serve
```

`--embedder auto` (the default) uses MiniLM when `sentence-transformers` is installed and otherwise falls back to hashing. `serve` follows the encoder stored in the persisted index unless `CITEWELL_EMBEDDER` is set. If the query encoder and index encoder disagree, the reading room rebuilds the index before answering.

### Docker Compose

```bash
docker compose up --build
```

The Compose service uses the hashing embedder so the image stays CPU-small. The reading room is on port 8000.

## Evaluation

Eval set: 38 answerable questions with gold document ids, plus 6 unanswerable questions. The answerable split includes the original handbook questions and harder paraphrases that avoid copying note wording. `k = 5`. Rerank off. Diversity cap `max_per_doc = 2`.

Answerable Recall@k and MRR are scored only on questions with gold documents. Abstain accuracy is reported separately: a correct answer on an answerable question, or a correct abstain on an unanswerable question. citewell abstains when content-term coverage of the retrieved passages is below `0.34`.

Hashing embedder (offline, labeled as such):

| mode | encoder | Recall@5 | MRR | citation hit rate |
| --- | --- | ---: | ---: | ---: |
| BM25 | bm25 | 1.000 | 0.906 | n/a |
| dense | hashing-v1 | 0.895 | 0.785 | n/a |
| hybrid | hashing-v1 | 0.974 | 0.819 | 0.974 |

Hybrid split rows, hashing: handbook Recall@5 0.964 / MRR 0.905 (`n = 28`); paraphrase Recall@5 1.000 / MRR 0.578 (`n = 10`). Faithfulness 1.000.

Abstain, hashing: accuracy 1.000, unanswerable abstain rate 1.000, answerable answer rate 1.000 (`n_answerable = 38`, `n_unanswerable = 6`).

MiniLM, CPU, after `pip install -e ".[ml]"`:

| mode | encoder | Recall@5 | MRR | citation hit rate |
| --- | --- | ---: | ---: | ---: |
| BM25 | bm25 | 1.000 | 0.906 | n/a |
| dense | all-MiniLM-L6-v2 | 0.947 | 0.890 | n/a |
| hybrid | all-MiniLM-L6-v2 | 0.974 | 0.947 | 0.974 |

Abstain, MiniLM: accuracy 1.000, unanswerable abstain rate 1.000, answerable answer rate 1.000 (`n_answerable = 38`, `n_unanswerable = 6`).

```bash
python -m citewell ingest --embedder hash
python -m citewell eval --embedder hash

python -m citewell ingest --embedder minilm
python -m citewell eval --embedder minilm
```

`citewell eval` also reports handbook and paraphrase hybrid rows, a faithfulness rate for quoted snippets, and abstain accuracy. `citewell eval --json report.json` writes per-question traces.

These numbers come from a real run of the expanded eval split. They are a smoke test of the loop, not a claim about open-domain RAG.

### Relevance cutoff

`citewell ask "Why does chunking use overlap?" --cutoff` drops passages whose relevance is below 0.65 of the strongest passage. Pass a value such as `--cutoff 0.8` to change it, or send `"cutoff": 0.65` to `/ask`. Relevance blends relative BM25 and dense scores with IDF-weighted term coverage in the passage and its title. The top passage is always kept, and abstention is decided before the cutoff. The cutoff is off by default.

`citewell eval --embedder hash --cutoff` compares both settings. Citation precision is the share of cited passages from a gold document.

| cutoff | citation hit rate | citation precision | passages cited |
| ---: | ---: | ---: | ---: |
| off | 0.974 | 0.342 | 5.00 |
| 0.50 | 0.974 | 0.503 | 3.50 |
| 0.65 | 0.974 | 0.702 | 2.45 |
| 0.80 | 0.868 | 0.723 | 1.74 |

The default was chosen on this same 38-question set, so expect some loss of recall on new questions.

### Offline passage reranker

`--rerank` needs the optional cross-encoder. `--passage-rerank` (or `"passage_rerank": true` on `/ask`) works offline in every retrieval mode. It rescores the top 12 candidates with a fixed linear mix of their original rank and IDF-weighted coverage of the question in the passage, in its best two-sentence window, in its title, and across its whole document.

`citewell eval --embedder hash --passage-rerank`, hybrid, `k = 5`:

| split | R@5 off | R@5 on | MRR off | MRR on |
| --- | ---: | ---: | ---: | ---: |
| answerable | 0.974 | 1.000 | 0.819 | 0.910 |
| handbook | 0.964 | 1.000 | 0.905 | 0.955 |
| paraphrase | 1.000 | 1.000 | 0.578 | 0.783 |

Abstain accuracy stays at 1.000. With the reranker and the 0.65 cutoff together, citation hit rate is 1.000 and citation precision is 0.722. The weights were checked against this same eval set.

### Retrieval ablation

`citewell ablate` runs eight configurations through the full answer path on the same index and reports deltas against hybrid. Use `--config bm25 --config rerank` to narrow it, `--markdown` for a table, and `--json PATH` to save it. The reading room runs the same comparison.

| config | R@k | MRR | cite | prec | cited | abstain |
| --- | --- | --- | --- | --- | --- | --- |
| hybrid | 0.974 | 0.819 | 0.974 | 0.342 | 5.00 | 1.000 |
| bm25 | 1.000 (+0.026) | 0.906 (+0.087) | 1.000 (+0.026) | 0.347 (+0.005) | 5.00 | 1.000 |
| dense | 0.895 (-0.079) | 0.785 (-0.034) | 0.895 (-0.079) | 0.300 (-0.042) | 4.74 | 0.955 |
| one-per-doc | 0.974 (+0.000) | 0.819 (+0.000) | 0.974 (+0.000) | 0.232 (-0.111) | 5.00 | 1.000 |
| no-cap | 0.974 (+0.000) | 0.819 (+0.000) | 0.974 (+0.000) | 0.347 (+0.005) | 5.00 | 1.000 |
| cutoff | 0.974 (+0.000) | 0.830 (+0.011) | 0.974 (+0.000) | 0.702 (+0.360) | 2.45 | 1.000 |
| rerank | 1.000 (+0.026) | 0.910 (+0.091) | 1.000 (+0.026) | 0.353 (+0.011) | 5.00 | 1.000 |
| rerank+cutoff | 1.000 (+0.026) | 0.912 (+0.093) | 1.000 (+0.026) | 0.722 (+0.380) | 2.45 | 1.000 |

## API

| method | path | purpose |
| --- | --- | --- |
| `GET` | `/live` | Process liveness. Does not load the index |
| `GET` | `/ready` | Readiness: index loaded, query encoder aligned with the persisted index, corpus not stale |
| `GET` | `/health` | Index status, query encoder, persisted index encoder, and corpus fingerprint |
| `GET` | `/config` | Retrieval modes, `k` bounds, abstain threshold, and active encoder |
| `GET` | `/settings` | Saved reading-room defaults for mode, `k`, diversity, and rerank |
| `PUT` | `/settings` | Update those defaults |
| `GET` | `/docs-index` | Handbook titles and document ids |
| `GET` | `/catalog` | Document hashes, chunk counts, excerpts, tags, collections, and whether the index is stale. Optional `tag` and `collection` filter the list |
| `GET` | `/catalog-export` | Catalog export with titles, tags, collections, and hashes. `format` is `markdown`, `json`, or `text` |
| `GET` | `/documents/{doc_id}` | Full source note for reading-room preview. Optional `snippet`, `start`, and `end` locate the supporting passage |
| `GET` | `/documents/{doc_id}/search` | Search inside one open source note and return matching passages with character spans |
| `GET` | `/documents/{doc_id}/related` | Sources related to one open note, excluding that note. Related lookup uses the persisted index and does not rebuild vectors |
| `GET` | `/documents/{doc_id}/outline` | Reading outline of one open source. Markdown headings are used when present; otherwise each paragraph is a section with character spans |
| `POST` | `/documents` | Upload a markdown note with front matter, then rebuild the index |
| `PUT` | `/documents/{doc_id}` | Replace an existing note, keeping its id, then rebuild the index |
| `POST` | `/ask` | `{ "question": "...", "k": 4, "mode": "hybrid", "max_per_doc": 2, "tag": "retrieval", "collection": "retrieval" }` → answer, citations, grouped sources, bibliography, retrieval debug, or an abstain payload |
| `POST` | `/bibliography` | Same lookup fields as `/ask` → bibliography of sources cited in the current answer |
| `GET` | `/ablation` | `?k=5&config=rerank` → comparison of retrieval configurations on the eval set |
| `GET` | `/unanswered` | Questions that abstained, with ask counts, missing terms, and the closest note |
| `DELETE` | `/unanswered/{id}` | Dismiss one question; `DELETE /unanswered` clears all |
| `POST` | `/citation-copy` | `{ "citation": { ... } }` or `{ "question": "...", "citations": [ ... ] }` → clipboard text for one citation or the current answer's citations, using the session citation style |
| `GET` | `/citation-style` | Citation style kept for the current reading session |
| `PUT` | `/citation-style` | `{ "style": "apa" }` → keep `card`, `apa`, `mla`, or `chicago` for this session |
| `POST` | `/export` | Same lookup fields plus `format` (`markdown`, `json`, or `text`) → downloadable citation export |
| `GET` | `/session` | Lookups recorded in the current reading session |
| `DELETE` | `/session` | Clear the current reading session |
| `POST` | `/session-export` | `{ "format": "markdown" }` → downloadable export of the reading session |
| `GET` | `/search` | `q`, `k`, `mode`, `max_per_doc`, optional `tag` and `collection` → retrieval hits with BM25, dense, and RRF scores |
| `GET` | `/source-notes` | List personal notes saved on source documents |
| `GET` | `/source-notes/{doc_id}` | Personal note on one source, or null when none is saved |
| `PUT` | `/source-notes` | `{ "doc_id": "chunking", "text": "..." }` → keep a personal note on that source |
| `DELETE` | `/source-notes/{doc_id}` | Clear the personal note on one source |
| `GET` | `/answer-feedback` | Saved helpful or not-helpful marks. Optional `question` returns one mark |
| `PUT` | `/answer-feedback` | `{ "question": "...", "helpful": true }` → mark an answer and keep that mark when the question is reopened |
| `GET` | `/recent-questions` | Short history of recent asks, separate from saved queries |
| `DELETE` | `/recent-questions` | Clear the recent-question history |
| `GET` | `/saved-queries` | List queries saved from the reading room |
| `POST` | `/saved-queries` | Save a question with mode, `k`, and `max_per_doc` |
| `DELETE` | `/saved-queries/{query_id}` | Remove one saved query |
| `GET` | `/bookmarks` | List saved passage bookmarks |
| `POST` | `/bookmarks` | Save a cited passage with document id, snippet, and optional span |
| `DELETE` | `/bookmarks/{bookmark_id}` | Remove one passage bookmark |
| `GET` | `/` | Reading-room UI |

## Reading room

The UI is a paper-and-ink reading room: a question desk, quoted answer passages, citation cards, a retrieval inspector, and a source-note reader. Empty, abstain, and error states stay on the page instead of disappearing into a blank layout.

Controls:

- `k` slider from 1 to 12
- retrieval mode: BM25, dense, or hybrid
- document diversity cap of two chunks per note, unless `max_per_doc` is raised
- optional rerank checkbox when the ML extra is installed
- example-question chips
- Enter to look up, Shift+Enter for a new line
- holdings filter over titles, document ids, and tags
- tag filter that limits catalog holdings and lookup search to matching notes
- collection filter that limits catalog holdings and lookup search to a named shelf of notes
- clickable holdings and citations that open the source note, with citations jumping to the supporting passage
- search inside the open source note and jump to a matching passage
- bookmark a cited passage and reopen it later from the reading room
- retrieval inspector with per-hit BM25, dense, and fused scores
- recent questions persisted on disk after each lookup, separate from saved queries
- saved queries that persist on disk and can be replayed or removed
- copy one citation card, or copy every citation on the current answer
- citation style for answers and copied citations, kept for the reading session
- mark an answer helpful or not, and show that mark when the question is reopened
- save a personal note on an open source and show it when that source is reopened
- show sources related to the open note and open one from that list
- show an outline of the open source and jump to a section
- list the sources cited in the current answer as a bibliography
- drop loosely related passages with a relevance cutoff
- reorder passages with the offline passage reranker
- compare retrieval configurations with an ablation table
- review unanswered questions and the terms the handbook is missing
- markdown and JSON export of the current answer and its citations
- session export of every lookup in the current reading session
- catalog export of holdings with titles, tags, collections, and SHA-256 hashes
- note upload that writes a markdown file and reindexes the corpus
- replace the open source note and rebuild the index with the active query encoder
- a settings form for default mode, `k`, chunks per note, and rerank

If content-term coverage of the retrieved passages is below `0.34`, the reading room abstains and does not present citation cards as support. Retrieval hits remain available in the API payload for inspection.

After `python -m citewell serve`, the holdings list is loaded from `/docs-index`. A lookup posts to `/ask` and renders quoted passages from the returned citations.

![citewell reading room before a lookup](docs/images/reading-room.png)

![citewell reading room with a cited answer](docs/images/reading-room-answer.png)

![citewell reading room abstaining on an off-topic question](docs/images/reading-room-abstain.png)

![citewell reading room on a narrow mobile viewport](docs/images/reading-room-mobile.png)

## Design notes

See [docs/design.md](docs/design.md) for chunking, hybrid fusion, optional rerank, citation policy, and evaluation.

## Limitations

- The sample corpus is twelve original handbook notes, not a production knowledge base.
- MiniLM and the optional cross-encoder download on first use and need the `[ml]` extra.
- The newest `sentence-transformers` releases may require a newer PyTorch than some CPU environments already have. This project pins `sentence-transformers<6`.
- The default generator is extractive. It quotes retrieved sentences rather than writing a free-form essay.
- Docker Compose uses the hashing embedder unless you extend the image with the ML extra.
- Some eval questions still share vocabulary with the handbook. The paraphrase split is harder, and unanswerable questions check abstain behavior rather than Recall@k.
- Abstain uses lexical content-term coverage. A paraphrase that shares almost no handbook tokens can abstain even when a dense encoder might have found a related note.

## Project layout

```
citewell/
  src/citewell/          package, API, and reading-room assets
  tests/                 pytest suite
  data/corpus/           original handbook notes
  data/eval/             gold questions
  docs/design.md         design notes
  docs/images/           architecture diagram
  Dockerfile
  docker-compose.yml
```

Corpus commands: `catalog` lists notes with hashes, chunk counts, tags, and collections, `catalog --tag retrieval` keeps notes with that tag, `catalog --collection retrieval` keeps notes on that named shelf, `show DOC_ID` prints one note, `show DOC_ID --search QUERY` lists matching passages inside that note, `show DOC_ID --outline` prints a reading outline, and `validate` checks front matter, ids, tags, collections, and bodies. `ask --tag retrieval` searches only notes that carry the tag. `ask --collection retrieval` searches only notes in that collection. Collection filters restrict retrieval after scoring and do not rebuild vectors. `status` reports whether the index is stale and whether the query encoder matches the persisted index. `recent` lists the short ask history in `.citewell/recent-questions.json`, and `recent --clear` empties it. `unanswered` lists questions that abstained, and `unanswered --dismiss ID` or `--clear` removes them. `saved list`, `saved add`, and `saved remove` keep named queries in `.citewell/saved-queries.json`. `bookmarks list`, `bookmarks add`, and `bookmarks remove` keep cited passages in `.citewell/bookmarks.json`. `copy` prints one citation or the current answer's citations for the clipboard. `citation-style` shows or sets the session style used by answers and copied citations. `feedback` marks an answer helpful or not helpful and lists those marks. `notes list`, `notes show`, `notes save`, and `notes clear` keep a personal note on a source in `.citewell/source-notes.json`. `related DOC_ID` lists other notes related to that source. Related lookup uses the persisted index and does not rebuild vectors. `bibliography QUESTION` lists the sources cited in that answer. Bibliography lookup uses the persisted index and does not rebuild vectors. `export` writes the answer and citations as markdown, JSON, or plain text. `session --export markdown` writes every lookup recorded in the current reading session. `catalog --export markdown` writes the catalog with titles, tags, collections, and hashes. `upload PATH` adds a note and rebuilds the index. `replace DOC_ID PATH` rewrites an existing note, keeps its id, and rebuilds the index with the active query encoder. `settings` shows or updates the reading-room defaults in `.citewell/settings.json`.

## License

MIT. See [LICENSE](LICENSE). Copyright 2026 Jason Q. Qin.
