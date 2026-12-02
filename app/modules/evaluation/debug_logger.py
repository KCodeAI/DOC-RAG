"""Dedicated per-question evaluation and live Q&A accuracy debug logger.

Provides two entry points:
1. `log_case_evaluation`: Called by `EvaluationRunner.run_single_case()` during offline benchmarks.
2. `log_live_qa_evaluation`: Called by `AnswerService.generate_answer()` for every live question
   submitted from the frontend/API (`/api/v1/query/answer`), logging retrieval/context/citation
   diagnostics and (when the query matches a known benchmark test case) ground-truth accuracy metrics.
"""

import logging
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from app.core.logging_utils import get_request_id, sanitize_log_text
from app.modules.evaluation.answer_evaluator import AnswerEvaluator
from app.modules.evaluation.dataset import load_evaluation_dataset
from app.modules.evaluation.metrics import calculate_citation_metrics
from app.modules.evaluation.retrieval_evaluator import RetrievalEvaluator
from app.modules.evaluation.schemas import (
    CaseEvaluationResult,
    EvaluationDataset,
    EvaluationTestCase,
)

logger = logging.getLogger("app.modules.evaluation.debug")

_DEFAULT_DATASET_PATH = Path("data/evaluation/dataset_v1.json")
_DATASET_CACHE: Dict[str, Tuple[float, EvaluationDataset]] = {}
_WHITESPACE_RE = re.compile(r"\s+")


def _normalize_question(text: str) -> str:
    """Normalize a question string for case-insensitive benchmark matching."""
    return _WHITESPACE_RE.sub(" ", (text or "").strip().lower())


def _safe_float(value: Any) -> Optional[float]:
    """Convert numeric values safely, returning None for non-numeric/mock attributes."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


_DIVIDER = "-" * 72


def _extract_chunk_diagnostics(
    chunks: Sequence[Any],
    selected_chunk_ids: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Summarize retrieved/ranked chunk scores, documents, and per-chunk debug rows."""
    sim_scores: List[float] = []
    rerank_scores: List[float] = []
    doc_summaries: List[str] = []
    seen_docs: Set[str] = set()
    chunk_entries: List[str] = []

    for idx, chunk in enumerate(chunks or [], start=1):
        is_dict = isinstance(chunk, dict)
        doc_id = chunk.get("document_id") if is_dict else getattr(chunk, "document_id", None)
        doc_name = chunk.get("document_name") if is_dict else getattr(chunk, "document_name", None)
        chunk_id = chunk.get("chunk_id") if is_dict else getattr(chunk, "chunk_id", None)
        heading = chunk.get("heading") if is_dict else getattr(chunk, "heading", None)
        heading_path = chunk.get("heading_path") if is_dict else getattr(chunk, "heading_path", None)
        content = chunk.get("content") if is_dict else getattr(chunk, "content", None)
        p_start = chunk.get("page_start") if is_dict else getattr(chunk, "page_start", None)
        p_end = chunk.get("page_end") if is_dict else getattr(chunk, "page_end", None)
        sim = _safe_float(chunk.get("similarity_score") if is_dict else getattr(chunk, "similarity_score", None))
        rerank = _safe_float(chunk.get("rerank_score") if is_dict else getattr(chunk, "rerank_score", None))
        lex = _safe_float(chunk.get("lexical_score") if is_dict else getattr(chunk, "lexical_score", None))
        heading_sc = _safe_float(chunk.get("heading_score") if is_dict else getattr(chunk, "heading_score", None))

        if sim is not None:
            sim_scores.append(sim)
        if rerank is not None:
            rerank_scores.append(rerank)

        doc_key = str(doc_id or doc_name or f"unknown-{idx}")
        if doc_key not in seen_docs:
            seen_docs.add(doc_key)
            doc_summaries.append(f"{doc_name or 'unknown'} ({doc_id})")

        page_span = f"p.{p_start}-{p_end}" if p_start is not None else "p.?"
        sim_str = f"{sim:.3f}" if sim is not None else "n/a"
        rerank_str = f"{rerank:.3f}" if rerank is not None else "n/a"
        lex_str = f"{lex:.3f}" if lex is not None else "n/a"
        head_str = f"{heading_sc:.3f}" if heading_sc is not None else "n/a"
        section = " > ".join(heading_path) if isinstance(heading_path, list) and heading_path else (heading or "n/a")
        raw_content = (content if isinstance(content, str) else "").strip()
        full_text = raw_content.replace("\n", "\n                 ") if raw_content else ""
        status_badge = ""
        if selected_chunk_ids is not None:
            status_badge = " [SELECTED]" if str(chunk_id) in selected_chunk_ids else " [SKIPPED]"
        chunk_entries.append(
            f"  [{idx}]{status_badge} {doc_name or doc_id} ({page_span}) | "
            f"sim={sim_str}  rerank={rerank_str}  lex={lex_str}  head={head_str}\n"
            f"      Chunk ID : {chunk_id}\n"
            f"      Section  : {section}\n"
            f"      Text     : {full_text}"
        )

    return {
        "total_chunks": len(chunks or []),
        "unique_docs_count": len(seen_docs),
        "unique_docs": doc_summaries,
        "top_similarity": max(sim_scores) if sim_scores else None,
        "avg_similarity": (sum(sim_scores) / len(sim_scores)) if sim_scores else None,
        "top_rerank": max(rerank_scores) if rerank_scores else None,
        "avg_rerank": (sum(rerank_scores) / len(rerank_scores)) if rerank_scores else None,
        "chunk_details": chunk_entries,
    }


def _build_metric_calculation_lines(
    test_case: EvaluationTestCase,
    ret_metrics: Any,
    ans_metrics: Optional[Any] = None,
    raw_citation_count: Optional[int] = None,
) -> List[str]:
    """Format a human-readable breakdown showing how each evaluation metric was computed."""
    expected_docs = set(test_case.expected_document_ids)
    retrieved_docs = list(getattr(ret_metrics, "retrieved_document_ids", []) or [])

    lines: List[str] = [
        "",
        "Metric Calculation:",
        f"  Expected Docs  : {test_case.expected_document_ids} (total={len(expected_docs)})",
        f"  Retrieved Docs : {retrieved_docs[:5]} (showing top {min(5, len(retrieved_docs))} of {len(retrieved_docs)})",
    ]

    if not expected_docs:
        p1 = ret_metrics.precision_at_k.get(1, 0.0)
        p3 = ret_metrics.precision_at_k.get(3, 0.0)
        r3 = ret_metrics.recall_at_k.get(3, 0.0)
        mrr = ret_metrics.reciprocal_rank
        ndcg3 = ret_metrics.ndcg_at_k.get(3, 0.0)
        note = "no docs expected & none retrieved" if not retrieved_docs else "no docs expected, retrieved docs are false positives"
        lines.extend([
            f"  P@1 / P@3      : {p1:.2f} / {p3:.2f}  ({note})",
            f"  R@3 / MRR      : {r3:.2f} / {mrr:.2f}  ({note})",
            f"  nDCG@3         : {ndcg3:.2f}  ({note})",
        ])
    else:
        hits_1 = sum(1 for d in retrieved_docs[:1] if d in expected_docs)
        hits_3 = sum(1 for d in retrieved_docs[:3] if d in expected_docs)
        unique_3 = len(set(retrieved_docs[:3]) & expected_docs)

        first_rank = next((idx for idx, d in enumerate(retrieved_docs, start=1) if d in expected_docs), None)
        mrr_detail = f"1 / {first_rank} = {ret_metrics.reciprocal_rank:.2f} (first relevant at rank #{first_rank})" if first_rank else "0.00 (no relevant doc in retrieved)"

        seen_rel: Set[str] = set()
        unique_ranks: List[int] = []
        dcg = 0.0
        for idx, d in enumerate(retrieved_docs[:3], start=1):
            if d in expected_docs and d not in seen_rel:
                seen_rel.add(d)
                unique_ranks.append(idx)
                dcg += 1.0 / math.log2(idx + 1)
        idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(3, len(expected_docs)) + 1))
        ndcg3 = ret_metrics.ndcg_at_k.get(3, 0.0)

        lines.extend([
            f"  P@1            : {hits_1} / 1 = {ret_metrics.precision_at_k.get(1, 0.0):.2f}  (relevant chunks in top 1 / 1)",
            f"  P@3            : {hits_3} / 3 = {ret_metrics.precision_at_k.get(3, 0.0):.2f}  (relevant chunks in top 3 / 3)",
            f"  R@3            : {unique_3} / {len(expected_docs)} = {ret_metrics.recall_at_k.get(3, 0.0):.2f}  (unique expected docs in top 3 / {len(expected_docs)})",
            f"  MRR            : {mrr_detail}",
            f"  nDCG@3         : DCG={dcg:.4f} / IDCG={idcg:.4f} = {ndcg3:.2f}  (unique hits at ranks {unique_ranks})",
        ])

    if ans_metrics is not None:
        total_pts = len(test_case.expected_answer_points)
        matched_pts = len(getattr(ans_metrics, "matched_points", []) or [])
        missing_pts = len(getattr(ans_metrics, "missing_points", []) or [])
        if test_case.expect_insufficient_evidence and ans_metrics.insufficient_evidence_correct:
            lines.append(f"  PointCov       : 1.00  (abstained as expected)")
        elif total_pts == 0:
            lines.append(f"  PointCov       : 1.00  (no expected points defined)")
        else:
            lines.append(f"  PointCov       : {matched_pts} / {total_pts} = {ans_metrics.point_coverage:.2f}  (matched={matched_pts}, missing={missing_pts})")

        unsupported = getattr(ans_metrics, "unsupported_citations", []) or []
        if raw_citation_count is not None and raw_citation_count > 0:
            valid_cits = max(0, raw_citation_count - len(unsupported))
            lines.append(f"  CitValid       : {valid_cits} / {raw_citation_count} = {ans_metrics.citation_validity:.2f}  (valid / total cited; unsupported={unsupported})")
        else:
            lines.append(f"  CitValid       : {ans_metrics.citation_validity:.2f}  (unsupported={unsupported})")

        exp_cit_count = len(test_case.expected_citations)
        lines.append(f"  CitCov         : {ans_metrics.citation_coverage:.2f}  (expected_citations={exp_cit_count})")

    return lines


def _find_matching_benchmark_case(
    question: str,
    dataset_path: Path = _DEFAULT_DATASET_PATH,
) -> Optional[EvaluationTestCase]:
    """Look up a live question in the benchmark dataset (cached by file mtime)."""
    if not question or not dataset_path.is_file():
        return None

    try:
        mtime = dataset_path.stat().st_mtime
        cache_key = str(dataset_path.resolve())
        cached = _DATASET_CACHE.get(cache_key)
        if cached is None or cached[0] != mtime:
            dataset = load_evaluation_dataset(dataset_path)
            _DATASET_CACHE[cache_key] = (mtime, dataset)
        else:
            dataset = cached[1]
    except Exception as exc:
        logger.debug("Benchmark lookup skipped (%s): %s", dataset_path, exc)
        return None

    target = _normalize_question(question)
    for tc in dataset.test_cases:
        if _normalize_question(tc.question) == target:
            return tc
    return None


def log_case_evaluation(
    test_case: EvaluationTestCase,
    result: CaseEvaluationResult,
    retrieved_chunks: Optional[Sequence[Any]] = None,
    context_tokens: int = 0,
    selected_chunks_count: Optional[int] = None,
    skipped_chunks_count: Optional[int] = None,
    context_preview: str = "",
    manifest_labels: Optional[Set[str]] = None,
    selected_chunk_ids: Optional[Set[str]] = None,
) -> None:
    """Emit structured per-question evaluation logs for an offline benchmark test case."""
    ret = result.retrieval_metrics
    ans = result.answer_metrics
    expected_docs = set(test_case.expected_document_ids)
    retrieved_docs = ret.retrieved_document_ids
    relevant_hits = sum(1 for d in retrieved_docs if d in expected_docs)
    unique_matched_docs = len(set(retrieved_docs) & expected_docs)
    diag = _extract_chunk_diagnostics(retrieved_chunks or [], selected_chunk_ids=selected_chunk_ids)

    top_sim = f"{diag['top_similarity']:.3f}" if diag["top_similarity"] is not None else "n/a"
    top_rerank = f"{diag['top_rerank']:.3f}" if diag["top_rerank"] is not None else "n/a"
    selected_str = str(selected_chunks_count) if selected_chunks_count is not None else str(len(retrieved_docs))
    skipped_str = str(skipped_chunks_count) if skipped_chunks_count is not None else "0"

    status_tag = "PASS" if result.passed else "FAIL"
    lines: List[str] = [
        "",
        _DIVIDER,
        f"[EVALUATION DEBUG LOGGER - BENCHMARK CASE: {test_case.id} | {status_tag}]",
        _DIVIDER,
        f"Question       : {sanitize_log_text(test_case.question, 160)}",
        f"Chunks         : retrieved={len(retrieved_docs)} (selected={selected_str}, skipped={skipped_str}) | "
        f"relevant_hits={relevant_hits} | docs_matched={unique_matched_docs}/{len(expected_docs)}",
        f"Scores         : top_sim={top_sim} | top_rerank={top_rerank} | context_tokens={context_tokens}",
        f"Retrieval      : P@1={ret.precision_at_k.get(1, 0.0):.2f}  P@3={ret.precision_at_k.get(3, 0.0):.2f}  "
        f"R@3={ret.recall_at_k.get(3, 0.0):.2f}  MRR={ret.reciprocal_rank:.2f}  nDCG@3={ret.ndcg_at_k.get(3, 0.0):.2f}",
    ]
    if ans is not None:
        lines.append(
            f"Answer Quality : PointCov={ans.point_coverage:.2f} | CitValid={ans.citation_validity:.2f} | "
            f"CitCov={ans.citation_coverage:.2f} | Missing={ans.missing_points}"
        )
    lines.append(f"Latency        : {result.total_latency_ms:.1f}ms")

    raw_cit_count = len(result.actual_citations or []) + len(getattr(ans, "unsupported_citations", []) or []) if ans is not None else None
    lines.extend(_build_metric_calculation_lines(test_case, ret, ans, raw_citation_count=raw_cit_count))

    if diag["chunk_details"]:
        lines.append("")
        lines.append("Retrieved Chunks:")
        lines.extend(diag["chunk_details"])

    if result.failure_reasons:
        lines.append("")
        lines.append(f"Failure Reasons: {' | '.join(result.failure_reasons)}")

    lines.append(_DIVIDER)
    logger.info("\n".join(lines))

    logger.debug(
        "[EVAL:%s] extra_details | expected_docs=%s | retrieved_docs=%s | manifest=%s | context_preview=%r",
        test_case.id,
        test_case.expected_document_ids,
        retrieved_docs,
        sorted(manifest_labels or set()),
        sanitize_log_text(context_preview, 300),
    )


def log_live_qa_evaluation(
    question: str,
    school_context: Any,
    context_res: Any,
    answer_text: str,
    raw_citation_tags: Sequence[str],
    validated_citations: Sequence[Any],
    insufficient_evidence: bool,
    conflicting_evidence: bool,
    status: str,
    retrieval_latency_ms: float = 0.0,
    generation_latency_ms: float = 0.0,
    dataset_path: Path = _DEFAULT_DATASET_PATH,
) -> None:
    """Log retrieval, context, citation, and (if benchmark-matched) ground-truth metrics for live frontend Q&A."""
    req_id = get_request_id()
    ranked_chunks = getattr(context_res, "ranked_chunks", None) or []
    source_manifest = getattr(context_res, "source_manifest", None) or []
    context_tokens = getattr(context_res, "total_tokens", 0) or 0
    token_budget = getattr(context_res, "token_budget", 0) or 0
    selected_count = getattr(context_res, "selected_chunks_count", 0) or 0
    skipped_count = getattr(context_res, "skipped_chunks_count", 0) or 0
    assembled_context = getattr(context_res, "assembled_context", "") or ""

    manifest_labels: Set[str] = {
        str(getattr(item, "citation_label", ""))
        for item in source_manifest
        if getattr(item, "citation_label", None)
    }
    selected_chunk_ids: Optional[Set[str]] = (
        {
            str(getattr(item, "chunk_id", ""))
            for item in source_manifest
            if getattr(item, "chunk_id", None)
        }
        if context_res is not None
        else None
    )
    cit_validity, _, unsupported_cits = calculate_citation_metrics(
        actual_citations=list(raw_citation_tags or []),
        expected_citations=[],
        manifest_labels=manifest_labels,
    )

    diag = _extract_chunk_diagnostics(ranked_chunks, selected_chunk_ids=selected_chunk_ids)
    top_sim = f"{diag['top_similarity']:.3f}" if diag["top_similarity"] is not None else "n/a"
    avg_sim = f"{diag['avg_similarity']:.3f}" if diag["avg_similarity"] is not None else "n/a"
    top_rerank = f"{diag['top_rerank']:.3f}" if diag["top_rerank"] is not None else "n/a"
    budget_pct = f"{(context_tokens / token_budget) * 100:.1f}%" if token_budget else "n/a"
    total_ms = retrieval_latency_ms + generation_latency_ms

    school_id = getattr(school_context, "school_id", None) or "unspecified"
    group_id = getattr(school_context, "group_id", None) or "unspecified"

    lines: List[str] = [
        "",
        _DIVIDER,
        f"[EVALUATION DEBUG LOGGER - LIVE Q&A]  (req={req_id})",
        _DIVIDER,
        f"Question       : {sanitize_log_text(question, 160)}",
        f"Scope & Status : school={school_id} | group={group_id} | status={status}",
        f"Retrieval      : chunks_retrieved={diag['total_chunks']} | selected={selected_count} | "
        f"skipped={skipped_count} | unique_docs={diag['unique_docs_count']}",
        f"Scores         : sim(top={top_sim}, avg={avg_sim}) | rerank(top={top_rerank})",
        f"Context        : {context_tokens} / {token_budget} tokens ({budget_pct})",
        f"Citations      : count={len(validated_citations or [])} | valid_rate={cit_validity:.2f} | "
        f"unsupported={unsupported_cits}",
        f"Evidence Flags : insufficient={insufficient_evidence} | conflicting={conflicting_evidence}",
        f"Latency        : retrieval={retrieval_latency_ms:.1f}ms | generation={generation_latency_ms:.1f}ms | "
        f"total={total_ms:.1f}ms",
    ]

    # If the live question matches a known benchmark test case, include ground-truth accuracy metrics.
    matched_case = _find_matching_benchmark_case(question, dataset_path=dataset_path)
    if matched_case is not None:
        ret_eval = RetrievalEvaluator(k_values=[1, 3, 5])
        ans_eval = AnswerEvaluator()
        ret_metrics = ret_eval.evaluate_retrieval(matched_case, ranked_chunks)
        ans_metrics = ans_eval.evaluate_answer(
            test_case=matched_case,
            actual_answer=answer_text,
            actual_citations=list(validated_citations or []),
            actual_insufficient_evidence=insufficient_evidence,
            actual_conflicting_evidence=conflicting_evidence,
            manifest_labels=manifest_labels,
        )
        expected_docs = set(matched_case.expected_document_ids)
        relevant_hits = sum(1 for d in ret_metrics.retrieved_document_ids if d in expected_docs)
        docs_matched = len(set(ret_metrics.retrieved_document_ids) & expected_docs)

        lines.extend([
            "",
            f"Benchmark Match: {matched_case.id} ({matched_case.name})",
            f"  Hits/Docs    : relevant_hits={relevant_hits} | docs_matched={docs_matched}/{len(expected_docs)}",
            f"  Retrieval    : P@1={ret_metrics.precision_at_k.get(1, 0.0):.2f}  "
            f"P@3={ret_metrics.precision_at_k.get(3, 0.0):.2f}  "
            f"R@3={ret_metrics.recall_at_k.get(3, 0.0):.2f}  "
            f"MRR={ret_metrics.reciprocal_rank:.2f}  "
            f"nDCG@3={ret_metrics.ndcg_at_k.get(3, 0.0):.2f}",
            f"  Answer       : PointCov={ans_metrics.point_coverage:.2f} | CitValid={ans_metrics.citation_validity:.2f} | "
            f"CitCov={ans_metrics.citation_coverage:.2f} | Missing={ans_metrics.missing_points}",
        ])
        lines.extend(
            _build_metric_calculation_lines(
                matched_case,
                ret_metrics,
                ans_metrics,
                raw_citation_count=len(raw_citation_tags or []),
            )
        )
    else:
        lines.append("Benchmark Match: None (live query; P@K/MRR/nDCG require ground truth in dataset_v1.json)")

    if diag["chunk_details"]:
        lines.append("")
        lines.append("Retrieved Chunks:")
        lines.extend(diag["chunk_details"])

    lines.append(_DIVIDER)
    logger.info("\n".join(lines))

    logger.debug(
        "[LIVE_EVAL] req=%s | docs=%s | manifest=%s | context_preview=%r",
        req_id,
        diag["unique_docs"],
        sorted(manifest_labels),
        sanitize_log_text(assembled_context, 300),
    )
