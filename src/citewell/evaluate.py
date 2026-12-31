"""Retrieval and citation metrics over a gold question set."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from citewell.answer import answer_question
from citewell.embeddings import Embedder
from citewell.index import HybridIndex
from citewell.paths import default_eval_path
from citewell.retrieve import search_bm25, search_dense


@dataclass
class EvalQuestion:
    id: str
    question: str
    gold_doc_ids: list[str]
    split: str = "handbook"

    @property
    def answerable(self) -> bool:
        return self.split != "unanswerable" and bool(self.gold_doc_ids)


@dataclass
class MetricRow:
    name: str
    recall_at_k: float
    mrr: float
    citation_hit_rate: float | None
    k: int
    n: int
    encoder: str
    split: str = "answerable"


@dataclass
class AbstainRow:
    accuracy: float
    unanswerable_abstain_rate: float
    answerable_answer_rate: float
    n_unanswerable: int
    n_answerable: int
    encoder: str
    k: int


def load_questions(path: Path | None = None) -> list[EvalQuestion]:
    path = path or default_eval_path()
    raw = json.loads(path.read_text(encoding="utf-8"))
    questions = []
    for item in raw:
        gold = [str(doc_id) for doc_id in item.get("gold_doc_ids", [])]
        split = str(item.get("split") or ("unanswerable" if not gold else "handbook"))
        questions.append(
            EvalQuestion(
                id=str(item["id"]),
                question=str(item["question"]),
                gold_doc_ids=gold,
                split=split,
            )
        )
    if not questions:
        raise ValueError(f"Eval set is empty: {path}")
    return questions


def answerable_questions(questions: list[EvalQuestion]) -> list[EvalQuestion]:
    return [item for item in questions if item.answerable]


def unanswerable_questions(questions: list[EvalQuestion]) -> list[EvalQuestion]:
    return [item for item in questions if not item.answerable]


def first_gold_rank(doc_ids: list[str], gold: set[str]) -> int | None:
    for rank, doc_id in enumerate(doc_ids, start=1):
        if doc_id in gold:
            return rank
    return None


def recall_at_k(doc_ids: list[str], gold: set[str], k: int) -> float:
    return 1.0 if set(doc_ids[:k]) & gold else 0.0


def mrr_score(doc_ids: list[str], gold: set[str]) -> float:
    rank = first_gold_rank(doc_ids, gold)
    return 0.0 if rank is None else 1.0 / rank


def citation_hit(cited_doc_ids: list[str], gold: set[str]) -> float:
    return 1.0 if set(cited_doc_ids) & gold else 0.0


def _unique_doc_ids(hits_doc_ids: list[str]) -> list[str]:
    seen: list[str] = []
    for doc_id in hits_doc_ids:
        if doc_id not in seen:
            seen.append(doc_id)
    return seen


def evaluate_retriever(
    index: HybridIndex,
    embedder: Embedder,
    questions: list[EvalQuestion],
    *,
    mode: str = "hybrid",
    k: int = 5,
    rerank: bool = False,
    split: str = "answerable",
) -> MetricRow:
    scored = answerable_questions(questions)
    if not scored:
        raise ValueError("No answerable questions to score")
    recalls: list[float] = []
    mrrs: list[float] = []
    cite_hits: list[float] = []
    for item in scored:
        gold = set(item.gold_doc_ids)
        if mode == "bm25":
            hits = search_bm25(index, item.question, k=k)
            cited: list[str] = []
        elif mode == "dense":
            hits = search_dense(index, item.question, embedder, k=k)
            cited = []
        elif mode == "hybrid":
            result = answer_question(index, item.question, embedder, k=k, rerank=rerank)
            hits = result.hits
            cited = [citation.doc_id for citation in result.citations]
        else:
            raise ValueError(f"Unknown eval mode: {mode}")
        doc_ids = _unique_doc_ids([hit.chunk.doc_id for hit in hits])
        recalls.append(recall_at_k(doc_ids, gold, k))
        mrrs.append(mrr_score(doc_ids, gold))
        if mode == "hybrid":
            cite_hits.append(citation_hit(cited, gold))
    n = len(scored)
    return MetricRow(
        name=mode,
        recall_at_k=sum(recalls) / n,
        mrr=sum(mrrs) / n,
        citation_hit_rate=(sum(cite_hits) / n) if cite_hits else None,
        k=k,
        n=n,
        encoder=embedder.name if mode != "bm25" else "bm25",
        split=split,
    )


def evaluate_abstain(
    index: HybridIndex,
    embedder: Embedder,
    questions: list[EvalQuestion],
    *,
    k: int = 5,
    rerank: bool = False,
) -> AbstainRow:
    answerable = answerable_questions(questions)
    unanswerable = unanswerable_questions(questions)
    answered_ok = 0
    for item in answerable:
        result = answer_question(index, item.question, embedder, k=k, rerank=rerank)
        if not result.abstained:
            answered_ok += 1
    abstained_ok = 0
    for item in unanswerable:
        result = answer_question(index, item.question, embedder, k=k, rerank=rerank)
        if result.abstained:
            abstained_ok += 1
    n_answerable = len(answerable)
    n_unanswerable = len(unanswerable)
    total = n_answerable + n_unanswerable
    correct = answered_ok + abstained_ok
    return AbstainRow(
        accuracy=(correct / total) if total else 0.0,
        unanswerable_abstain_rate=(abstained_ok / n_unanswerable) if n_unanswerable else 0.0,
        answerable_answer_rate=(answered_ok / n_answerable) if n_answerable else 0.0,
        n_unanswerable=n_unanswerable,
        n_answerable=n_answerable,
        encoder=embedder.name,
        k=k,
    )


def run_eval(
    index: HybridIndex,
    embedder: Embedder,
    questions: list[EvalQuestion] | None = None,
    *,
    k: int = 5,
    rerank: bool = False,
) -> list[MetricRow]:
    questions = questions or load_questions()
    return [
        evaluate_retriever(index, embedder, questions, mode="bm25", k=k),
        evaluate_retriever(index, embedder, questions, mode="dense", k=k),
        evaluate_retriever(index, embedder, questions, mode="hybrid", k=k, rerank=rerank),
    ]


def format_eval_table(rows: list[MetricRow], abstain: AbstainRow | None = None) -> str:
    header = f"{'mode':<10} {'encoder':<42} {'k':>3} {'R@k':>7} {'MRR':>7} {'cite':>7}"
    lines = [header, "-" * len(header)]
    for row in rows:
        cite = "  n/a " if row.citation_hit_rate is None else f"{row.citation_hit_rate:7.3f}"
        lines.append(
            f"{row.name:<10} {row.encoder:<42} {row.k:3d} "
            f"{row.recall_at_k:7.3f} {row.mrr:7.3f} {cite}"
        )
    if rows:
        lines.append(f"answerable questions: {rows[0].n}")
    if abstain is not None:
        lines.append(
            "abstain: "
            f"accuracy={abstain.accuracy:.3f}  "
            f"unanswerable_abstain={abstain.unanswerable_abstain_rate:.3f}  "
            f"answerable_answer={abstain.answerable_answer_rate:.3f}  "
            f"n_unanswerable={abstain.n_unanswerable}  "
            f"n_answerable={abstain.n_answerable}"
        )
    return "\n".join(lines)
