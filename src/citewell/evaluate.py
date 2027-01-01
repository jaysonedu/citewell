"""Retrieval and citation metrics over a gold question set."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from citewell.answer import answer_question
from citewell.embeddings import Embedder
from citewell.grounding import snippet_is_grounded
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
class QuestionTrace:
    id: str
    split: str
    question: str
    gold_doc_ids: list[str]
    retrieved_doc_ids: list[str]
    cited_doc_ids: list[str]
    recall_at_k: float | None
    mrr: float | None
    citation_hit: float | None
    abstained: bool
    coverage: float
    grounded: bool
    latency_ms: float
    mode: str
    k: int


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


def questions_for_split(questions: list[EvalQuestion], split: str) -> list[EvalQuestion]:
    if split == "answerable":
        return answerable_questions(questions)
    if split == "unanswerable":
        return unanswerable_questions(questions)
    return [item for item in questions if item.split == split and item.answerable]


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
    scored = questions_for_split(questions, split)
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


def trace_hybrid_question(
    index: HybridIndex,
    embedder: Embedder,
    item: EvalQuestion,
    *,
    k: int = 5,
    rerank: bool = False,
) -> QuestionTrace:
    started = time.perf_counter()
    result = answer_question(index, item.question, embedder, k=k, rerank=rerank)
    latency_ms = (time.perf_counter() - started) * 1000.0
    retrieved = _unique_doc_ids([hit.chunk.doc_id for hit in result.hits])
    cited = [citation.doc_id for citation in result.citations]
    hit_text = {hit.chunk.chunk_id: hit.chunk.text for hit in result.hits}
    grounded = True
    if result.citations:
        grounded = all(
            snippet_is_grounded(citation.snippet, hit_text.get(citation.chunk_id, ""))
            for citation in result.citations
        )
    gold = set(item.gold_doc_ids)
    answerable = item.answerable
    return QuestionTrace(
        id=item.id,
        split=item.split,
        question=item.question,
        gold_doc_ids=list(item.gold_doc_ids),
        retrieved_doc_ids=retrieved,
        cited_doc_ids=cited,
        recall_at_k=recall_at_k(retrieved, gold, k) if answerable else None,
        mrr=mrr_score(retrieved, gold) if answerable else None,
        citation_hit=citation_hit(cited, gold) if answerable else None,
        abstained=result.abstained,
        coverage=result.coverage,
        grounded=grounded if not result.abstained else True,
        latency_ms=latency_ms,
        mode="hybrid",
        k=k,
    )


def faithfulness_rate(traces: list[QuestionTrace]) -> float:
    answered = [trace for trace in traces if not trace.abstained]
    if not answered:
        return 1.0
    return sum(1.0 for trace in answered if trace.grounded) / len(answered)


def build_eval_report(
    index: HybridIndex,
    embedder: Embedder,
    questions: list[EvalQuestion] | None = None,
    *,
    k: int = 5,
    rerank: bool = False,
) -> dict[str, object]:
    questions = questions or load_questions()
    rows = run_eval(index, embedder, questions, k=k, rerank=rerank)
    split_rows = []
    for split in ("handbook", "paraphrase"):
        if questions_for_split(questions, split):
            split_rows.append(
                evaluate_retriever(
                    index,
                    embedder,
                    questions,
                    mode="hybrid",
                    k=k,
                    rerank=rerank,
                    split=split,
                )
            )
    abstain = evaluate_abstain(index, embedder, questions, k=k, rerank=rerank)
    traces = [
        trace_hybrid_question(index, embedder, item, k=k, rerank=rerank) for item in questions
    ]
    return {
        "encoder": embedder.name,
        "k": k,
        "rerank": rerank,
        "metrics": [asdict(row) for row in rows],
        "splits": [asdict(row) for row in split_rows],
        "abstain": asdict(abstain),
        "faithfulness": faithfulness_rate(traces),
        "traces": [asdict(trace) for trace in traces],
    }


def evaluate_cutoff(
    index: HybridIndex,
    embedder: Embedder,
    questions: list[EvalQuestion],
    *,
    cutoff: float,
    k: int = 5,
    rerank: bool = False,
    passage_rerank: bool = False,
) -> dict[str, float]:
    """Compare citation quality with and without a relevance cutoff."""
    scored = answerable_questions(questions)
    if not scored:
        raise ValueError("Cutoff evaluation needs answerable questions")
    hits = precision = kept = dropped = 0.0
    for item in scored:
        gold = set(item.gold_doc_ids)
        result = answer_question(
            index, item.question, embedder, k=k, rerank=rerank, cutoff=cutoff,
            passage_rerank=passage_rerank,
        )
        cited = [citation.doc_id for citation in result.citations]
        hits += citation_hit(cited, gold)
        if cited:
            precision += sum(1 for doc_id in cited if doc_id in gold) / len(cited)
        kept += len(cited)
        dropped += len(result.dropped)
    n = len(scored)
    return {
        "cutoff": cutoff,
        "k": k,
        "n": n,
        "citation_hit_rate": hits / n,
        "citation_precision": precision / n,
        "mean_citations": kept / n,
        "mean_dropped": dropped / n,
    }


def format_cutoff_table(rows: list[dict[str, float]]) -> str:
    header = f"{'cutoff':<8} {'k':>3} {'cite':>7} {'prec':>7} {'cited':>7} {'dropped':>8}"
    lines = ["Relevance cutoff", header, "-" * len(header)]
    for row in rows:
        lines.append(
            f"{row['cutoff']:<8.2f} {row['k']:3d} {row['citation_hit_rate']:7.3f} "
            f"{row['citation_precision']:7.3f} {row['mean_citations']:7.2f} "
            f"{row['mean_dropped']:8.2f}"
        )
    return "\n".join(lines)


def evaluate_passage_rerank(
    index: HybridIndex,
    embedder: Embedder,
    questions: list[EvalQuestion],
    *,
    k: int = 5,
) -> list[dict[str, object]]:
    """Compare hybrid retrieval with and without the offline passage reranker."""
    rows: list[dict[str, object]] = []
    for split in ("answerable", "handbook", "paraphrase"):
        scored = questions_for_split(questions, split)
        if not scored:
            continue
        for enabled in (False, True):
            recalls, mrrs = [], []
            correct = 0
            for item in scored:
                gold = set(item.gold_doc_ids)
                result = answer_question(
                    index, item.question, embedder, k=k, passage_rerank=enabled
                )
                doc_ids = _unique_doc_ids([hit.chunk.doc_id for hit in result.hits])
                recalls.append(recall_at_k(doc_ids, gold, k))
                mrrs.append(mrr_score(doc_ids, gold))
                correct += 0 if result.abstained else 1
            n = len(scored)
            row: dict[str, object] = {
                "split": split,
                "passage_rerank": enabled,
                "n": n,
                "recall_at_k": sum(recalls) / n,
                "mrr": sum(mrrs) / n,
                "abstain_accuracy": None,
            }
            if split == "answerable":
                for item in unanswerable_questions(questions):
                    result = answer_question(
                        index, item.question, embedder, k=k, passage_rerank=enabled
                    )
                    correct += 1 if result.abstained else 0
                row["abstain_accuracy"] = correct / len(questions)
            rows.append(row)
    return rows


def format_rerank_table(rows: list[dict[str, object]]) -> str:
    header = f"{'split':<12} {'rerank':<8} {'n':>3} {'R@k':>7} {'MRR':>7} {'abstain':>8}"
    lines = ["Passage reranker", header, "-" * len(header)]
    for row in rows:
        accuracy = row["abstain_accuracy"]
        lines.append(
            f"{row['split']:<12} {'on' if row['passage_rerank'] else 'off':<8} {row['n']:3d} "
            f"{row['recall_at_k']:7.3f} {row['mrr']:7.3f} "
            + ("     n/a" if accuracy is None else f"{accuracy:8.3f}")
        )
    return "\n".join(lines)


def write_eval_report(report: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def format_eval_table(
    rows: list[MetricRow],
    abstain: AbstainRow | None = None,
    *,
    splits: list[MetricRow] | None = None,
    faithfulness: float | None = None,
) -> str:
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
    if splits:
        for row in splits:
            cite = "  n/a " if row.citation_hit_rate is None else f"{row.citation_hit_rate:7.3f}"
            lines.append(
                f"{row.split:<10} {row.encoder:<42} {row.k:3d} "
                f"{row.recall_at_k:7.3f} {row.mrr:7.3f} {cite}"
            )
    if faithfulness is not None:
        lines.append(f"faithfulness: {faithfulness:.3f}")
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
