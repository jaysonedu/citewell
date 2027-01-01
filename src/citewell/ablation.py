"""Compare retrieval configurations on one eval set and one persisted index."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

from citewell.answer import answer_question
from citewell.cutoff import DEFAULT_CUTOFF
from citewell.embeddings import Embedder
from citewell.evaluate import EvalQuestion, citation_hit, load_questions, mrr_score, recall_at_k
from citewell.index import HybridIndex

BASELINE = "hybrid"
DELTA_METRICS = ("recall_at_k", "mrr", "citation_hit_rate", "citation_precision")


@dataclass(frozen=True)
class AblationConfig:
    name: str
    description: str
    mode: str = "hybrid"
    max_per_doc: int = 2
    cutoff: float = 0.0
    passage_rerank: bool = False


CONFIGS = (
    AblationConfig("hybrid", "Hybrid fusion baseline"),
    AblationConfig("bm25", "BM25 only", mode="bm25"),
    AblationConfig("dense", "Dense only", mode="dense"),
    AblationConfig("one-per-doc", "One passage per document", max_per_doc=1),
    AblationConfig("no-cap", "No per-document cap", max_per_doc=12),
    AblationConfig("cutoff", "Hybrid with relevance cutoff", cutoff=DEFAULT_CUTOFF),
    AblationConfig("rerank", "Hybrid with passage reranker", passage_rerank=True),
    AblationConfig(
        "rerank+cutoff",
        "Passage reranker and relevance cutoff",
        cutoff=DEFAULT_CUTOFF,
        passage_rerank=True,
    ),
)


def select_configs(names: list[str] | None) -> list[AblationConfig]:
    """Return the requested configs with the baseline first."""
    known = {config.name: config for config in CONFIGS}
    if not names:
        return list(CONFIGS)
    unknown = [name for name in names if name not in known]
    if unknown:
        raise ValueError(f"Unknown config: {', '.join(unknown)}. Choose from {', '.join(known)}")
    return [known[name] for name in dict.fromkeys([BASELINE, *names])]


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _measure(
    index: HybridIndex,
    embedder: Embedder,
    questions: list[EvalQuestion],
    config: AblationConfig,
    k: int,
) -> dict[str, object]:
    recalls: list[float] = []
    mrrs: list[float] = []
    hits: list[float] = []
    precisions: list[float] = []
    counts: list[float] = []
    correct = 0
    started = time.perf_counter()
    for item in questions:
        result = answer_question(
            index,
            item.question,
            embedder,
            k=k,
            mode=config.mode,
            max_per_doc=config.max_per_doc,
            cutoff=config.cutoff,
            passage_rerank=config.passage_rerank,
        )
        correct += int(result.abstained != item.answerable)
        if not item.answerable:
            continue
        gold = set(item.gold_doc_ids)
        doc_ids = list(dict.fromkeys(hit.chunk.doc_id for hit in result.hits))
        cited = [citation.doc_id for citation in result.citations]
        recalls.append(recall_at_k(doc_ids, gold, k))
        mrrs.append(mrr_score(doc_ids, gold))
        hits.append(citation_hit(cited, gold))
        precisions.append(_mean([float(doc_id in gold) for doc_id in cited]))
        counts.append(float(len(cited)))
    elapsed = (time.perf_counter() - started) * 1000.0
    return {
        **asdict(config),
        "recall_at_k": _mean(recalls),
        "mrr": _mean(mrrs),
        "citation_hit_rate": _mean(hits),
        "citation_precision": _mean(precisions),
        "mean_citations": _mean(counts),
        "abstain_accuracy": correct / len(questions),
        "latency_ms": elapsed / len(questions),
    }


def run_ablation(
    index: HybridIndex,
    embedder: Embedder,
    questions: list[EvalQuestion] | None = None,
    *,
    k: int = 5,
    configs: list[str] | None = None,
) -> dict[str, object]:
    if not 1 <= k <= 12:
        raise ValueError("k must be between 1 and 12")
    questions = questions or load_questions()
    answerable = sum(1 for item in questions if item.answerable)
    if not answerable:
        raise ValueError("Ablation needs at least one answerable question")
    rows = [_measure(index, embedder, questions, c, k) for c in select_configs(configs)]
    base = rows[0]
    for row in rows:
        row["delta"] = {m: float(row[m]) - float(base[m]) for m in DELTA_METRICS}
    best = max(rows, key=lambda row: (row["mrr"], row["citation_precision"]))
    return {
        "encoder": embedder.name,
        "k": k,
        "baseline": BASELINE,
        "n_answerable": answerable,
        "n_unanswerable": len(questions) - answerable,
        "best": best["name"],
        "rows": rows,
    }


_COLUMNS = (
    ("config", "name"),
    ("R@k", "recall_at_k"),
    ("MRR", "mrr"),
    ("cite", "citation_hit_rate"),
    ("prec", "citation_precision"),
    ("cited", "mean_citations"),
    ("abstain", "abstain_accuracy"),
)


def _cells(row: dict) -> list[str]:
    cells = [str(row["name"])]
    for _, key in _COLUMNS[1:]:
        cell = f"{row[key]:.2f}" if key == "mean_citations" else f"{row[key]:.3f}"
        if key in DELTA_METRICS and row["name"] != BASELINE:
            cell += f" ({row['delta'][key]:+.3f})"
        cells.append(cell)
    return cells


def format_ablation(report: dict, *, markdown: bool = False) -> str:
    title = (
        f"Ablation: encoder {report['encoder']}, k={report['k']}, "
        f"{report['n_answerable']} answerable and {report['n_unanswerable']} unanswerable "
        f"questions, deltas against {report['baseline']}"
    )
    table = [[label for label, _ in _COLUMNS], *[_cells(row) for row in report["rows"]]]
    footer = f"Best by MRR: {report['best']}"
    if markdown:
        lines = ["| " + " | ".join(row) + " |" for row in table]
        lines.insert(1, "|" + " --- |" * len(_COLUMNS))
        return "\n".join([title, "", *lines, "", footer])
    widths = [max(len(row[i]) for row in table) for i in range(len(_COLUMNS))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)).rstrip()
             for row in table]
    lines.insert(1, "-" * len(lines[0]))
    return "\n".join([title, *lines, footer])
