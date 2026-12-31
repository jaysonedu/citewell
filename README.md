# citewell

Hybrid retrieval with citations.

citewell is a local, CPU-only question answering stack. It chunks a small handbook corpus, retrieves with BM25 and dense vectors, and returns answers that point back to source passages.

## Status

The repository is being built in stages:

1. Document ingest and overlapping chunks
2. Hybrid retrieval and optional rerank
3. Citation-backed answers, evaluation, and a CLI
4. FastAPI, a reading-room UI, and Docker Compose

## Problem

Keyword search misses paraphrases. Dense search misses rare terms. Ungrounded generation invents sources. citewell keeps both retrievers, fuses their ranks, and requires every answer to cite retrieved chunks.

## Architecture

```
corpus markdown
    -> chunk with overlap and source spans
    -> BM25 index + dense vectors
    -> hybrid fusion (optional cross-encoder rerank)
    -> extractive answer with citation cards
```

## Quick start

Install and test instructions will live here for Windows PowerShell and bash.

## Evaluation

Recall@k, MRR, and citation hit rate will be reported from a real run.

## Design notes

See [docs/design.md](docs/design.md).

## Limitations

The default MiniLM encoder downloads on first use. Tests and CI use a hashing embedder so they stay offline.

## Project layout

```
citewell/
  src/citewell/     Python package
  tests/            pytest suite
  data/corpus/      original handbook notes
  data/eval/        gold questions
  docs/             design notes
```

## License

MIT. See [LICENSE](LICENSE).
