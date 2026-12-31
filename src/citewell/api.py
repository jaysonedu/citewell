"""Minimal FastAPI surface so `serve` works before the reading-room UI lands."""

from __future__ import annotations

from fastapi import FastAPI

app = FastAPI(title="citewell", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
