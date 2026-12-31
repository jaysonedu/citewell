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

1. Load original markdown notes from `data/corpus/`.
2. Chunk each note with configurable size and overlap, storing document id, title, and character spans.
3. Build a BM25 index and a NumPy matrix of dense vectors.
4. Retrieve with both signals and fuse ranks with Reciprocal Rank Fusion.
5. Optionally rerank the candidate pool with a cross-encoder when that model is available.
6. Write an extractive answer that quotes supporting sentences and returns citation cards.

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
python -m citewell ask --embedder hash "Why does chunking use overlap?"
python -m citewell eval --embedder hash
python -m citewell serve
```

`--embedder auto` (the default) uses MiniLM when `sentence-transformers` is installed and otherwise falls back to hashing.

### Docker Compose

```bash
docker compose up --build
```

The Compose service uses the hashing embedder so the image stays CPU-small. The reading room is on port 8000.

## Evaluation

Eval set: 28 questions with gold document ids, written against the bundled handbook. `k = 5`. Rerank off.

Hashing embedder (offline, labeled as such):

| mode | encoder | Recall@5 | MRR | citation hit rate |
| --- | --- | ---: | ---: | ---: |
| BM25 | bm25 | 1.000 | 0.949 | n/a |
| dense | hashing-v1 | 0.929 | 0.869 | n/a |
| hybrid | hashing-v1 | 0.964 | 0.905 | 0.964 |

MiniLM, CPU, after `pip install -e ".[ml]"`:

| mode | encoder | Recall@5 | MRR | citation hit rate |
| --- | --- | ---: | ---: | ---: |
| BM25 | bm25 | 1.000 | 0.949 | n/a |
| dense | all-MiniLM-L6-v2 | 1.000 | 0.940 | n/a |
| hybrid | all-MiniLM-L6-v2 | 1.000 | 1.000 | 1.000 |

```bash
python -m citewell ingest --embedder hash
python -m citewell eval --embedder hash

python -m citewell ingest --embedder minilm
python -m citewell eval --embedder minilm
```

These numbers come from the in-domain handbook questions. They are a smoke test of the loop, not a claim about open-domain RAG.

## API

| method | path | purpose |
| --- | --- | --- |
| `GET` | `/health` | Index status and encoder name |
| `GET` | `/docs-index` | Handbook titles and document ids |
| `POST` | `/ask` | `{ "question": "...", "k": 4, "mode": "hybrid" }` → answer, citations, and retrieval debug |
| `GET` | `/search` | `q`, `k`, `mode` → retrieval hits with BM25, dense, and RRF scores |
| `GET` | `/` | Reading-room UI |

## Reading room

The UI is a paper-and-ink reading room: a question desk, an answer panel, and citation cards with the document title and quoted snippet. Empty and error states stay on the page instead of disappearing into a blank layout.

After `python -m citewell serve`, the holdings list is loaded from `/docs-index`. A lookup posts to `/ask` and renders the returned cards.

![citewell reading room before a lookup](docs/images/reading-room.png)

![citewell reading room with a cited answer](docs/images/reading-room-answer.png)

## Design notes

See [docs/design.md](docs/design.md) for chunking, hybrid fusion, optional rerank, citation policy, and evaluation.

## Limitations

- The sample corpus is twelve original handbook notes, not a production knowledge base.
- MiniLM and the optional cross-encoder download on first use and need the `[ml]` extra.
- The newest `sentence-transformers` releases may require a newer PyTorch than some CPU environments already have. This project pins `sentence-transformers<6`.
- The default generator is extractive. It quotes retrieved sentences rather than writing a free-form essay.
- Docker Compose uses the hashing embedder unless you extend the image with the ML extra.
- Eval questions share vocabulary with the handbook, so scores are higher than they would be on unrelated queries.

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

## License

MIT. See [LICENSE](LICENSE). Copyright 2026 Jason Q. Qin.
