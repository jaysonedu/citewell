# Contributing

Thanks for looking at citewell. This is a portfolio project, and small, focused changes are welcome.

## Setup

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,serve]"
```

bash:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev,serve]"
```

Dense MiniLM embeddings need the optional ML extra:

```bash
pip install -e ".[ml]"
```

Unit tests use a deterministic hashing embedder and do not download models.

## Checks

```bash
ruff check src tests
pytest
```

## Pull requests

1. Branch from `main`.
2. Keep commits small and conventional (`feat:`, `docs:`, `test:`, `ci:`, `fix:`).
3. Add or update tests for retrieval, citations, or API behavior you change.
4. Do not commit model weights, index artifacts, or secrets.

## Corpus

Documents under `data/corpus/` are original handbook notes. Do not paste copyrighted articles into the corpus or the eval set.
