"""
Batch Evaluation Service (Milestone 3.4)
========================================
Handles CSV parsing, row-level validation, batch execution through the
EvaluationOrchestrator, error isolation, and aggregated statistics computation.
"""
from __future__ import annotations

import csv
import io
import logging
from typing import Any

from backend.schemas.models import (
    BatchEvaluationResponse,
    BatchItemResult,
    BatchSummaryStats,
    EvaluationSubmission,
    HallucinationLevel,
    Verdict,
)

logger = logging.getLogger(__name__)


def parse_and_validate_csv(csv_bytes: bytes) -> tuple[list[dict[str, Any]], list[BatchItemResult]]:
    """
    Parse uploaded CSV bytes and validate required/optional columns and per-row fields.

    Supported columns (case-insensitive, whitespace-trimmed):
      - question (required, min 5 chars)
      - ai_response (required, non-empty)
      - reference_answer (optional)
      - source_document (optional)

    Returns:
      (valid_rows, invalid_items)
    """
    try:
        text = csv_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = csv_bytes.decode("latin-1", errors="ignore")

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("CSV file is empty or missing a header row.")

    # Map normalized header -> original header
    header_map: dict[str, str] = {}
    for col in reader.fieldnames:
        if col is not None:
            header_map[col.strip().lower()] = col

    if "question" not in header_map or "ai_response" not in header_map:
        raise ValueError(
            "CSV must contain 'question' and 'ai_response' columns. "
            f"Found columns: {list(header_map.keys())}"
        )

    valid_rows: list[dict[str, Any]] = []
    invalid_items: list[BatchItemResult] = []

    for row_idx, raw_row in enumerate(reader, start=1):
        q = (raw_row.get(header_map["question"]) or "").strip()
        ans = (raw_row.get(header_map["ai_response"]) or "").strip()
        ref = (
            (raw_row.get(header_map["reference_answer"]) or "").strip()
            if "reference_answer" in header_map
            else None
        )
        doc = (
            (raw_row.get(header_map["source_document"]) or "").strip()
            if "source_document" in header_map
            else None
        )

        # Row-level validation
        errors = []
        if not q:
            errors.append("Missing question")
        elif len(q) < 5:
            errors.append("Question must be at least 5 characters")
        if not ans:
            errors.append("Missing ai_response")

        if errors:
            invalid_items.append(
                BatchItemResult(
                    row_number=row_idx,
                    question=q or "(empty)",
                    ai_response=ans or "(empty)",
                    reference_answer=ref or None,
                    status="invalid",
                    error="; ".join(errors),
                    result=None,
                )
            )
            continue

        valid_rows.append(
            {
                "row_number": row_idx,
                "question": q,
                "ai_response": ans,
                "reference_answer": ref or None,
                "source_document": doc or None,
            }
        )

    return valid_rows, invalid_items


def compute_batch_stats(items: list[BatchItemResult]) -> BatchSummaryStats:
    """Compute aggregated batch-level statistics from all item outcomes."""
    total_rows = len(items)
    invalid_rows = sum(1 for i in items if i.status == "invalid")
    failed_count = sum(1 for i in items if i.status == "failed")
    completed_items = [i for i in items if i.status == "completed" and i.result is not None]
    completed_count = len(completed_items)
    valid_rows = total_rows - invalid_rows

    pass_count = 0
    ni_count = 0
    fail_count = 0
    overall_scores: list[float] = []
    rel_scores: list[float] = []
    acc_scores: list[float] = []
    hal_scores: list[float] = []
    comp_scores: list[float] = []
    hallucinated_count = 0

    for item in completed_items:
        res = item.result
        assert res is not None
        if res.verdict == Verdict.PASS:
            pass_count += 1
        elif res.verdict == Verdict.PARTIAL:
            ni_count += 1
        elif res.verdict == Verdict.FAIL:
            fail_count += 1

        if res.overall_score is not None:
            overall_scores.append(res.overall_score)
        if res.relevance is not None:
            rel_scores.append(res.relevance.score)
        if res.accuracy is not None:
            acc_scores.append(res.accuracy.score)
        if res.hallucination is not None:
            hal_scores.append(res.hallucination.score)
        if res.completeness is not None:
            comp_scores.append(res.completeness.score)

        has_hal = (
            (res.hallucination_level is not None and res.hallucination_level != HallucinationLevel.NONE)
            or len(res.flagged_claims) > 0
        )
        if has_hal:
            hallucinated_count += 1

    def _avg(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 2) if vals else 0.0

    hal_freq = round((hallucinated_count / completed_count) * 100.0, 1) if completed_count > 0 else 0.0

    return BatchSummaryStats(
        total_rows=total_rows,
        valid_rows=valid_rows,
        invalid_rows=invalid_rows,
        completed_count=completed_count,
        failed_count=failed_count,
        pass_count=pass_count,
        needs_improvement_count=ni_count,
        fail_count=fail_count,
        avg_overall_score=_avg(overall_scores),
        avg_relevance=_avg(rel_scores),
        avg_accuracy=_avg(acc_scores),
        avg_hallucination=_avg(hal_scores),
        avg_completeness=_avg(comp_scores),
        hallucination_frequency=hal_freq,
    )


def run_batch_evaluation_sync(
    csv_bytes: bytes,
    filename: str,
    orchestrator: Any,
) -> tuple[BatchEvaluationResponse, list[Any]]:
    """
    Validate CSV, evaluate all valid rows through the orchestrator without
    terminating on individual failures, and return (BatchEvaluationResponse, completed_results).
    """
    valid_rows, invalid_items = parse_and_validate_csv(csv_bytes)
    all_items: list[BatchItemResult] = list(invalid_items)
    completed_results: list[Any] = []

    for row in valid_rows:
        try:
            submission = EvaluationSubmission(
                question=row["question"],
                ai_response=row["ai_response"],
                reference_answer=row["reference_answer"],
                source_document=row["source_document"],
            )
            res = orchestrator.evaluate(submission)
            completed_results.append(res)
            all_items.append(
                BatchItemResult(
                    row_number=row["row_number"],
                    evaluation_id=res.evaluation_id,
                    question=row["question"],
                    ai_response=row["ai_response"],
                    reference_answer=row["reference_answer"],
                    status="completed",
                    result=res,
                )
            )
        except Exception as exc:
            logger.error("Batch row %d failed: %s", row["row_number"], exc)
            all_items.append(
                BatchItemResult(
                    row_number=row["row_number"],
                    question=row["question"],
                    ai_response=row["ai_response"],
                    reference_answer=row["reference_answer"],
                    status="failed",
                    error=str(exc)[:300],
                    result=None,
                )
            )

    all_items.sort(key=lambda x: x.row_number)
    stats = compute_batch_stats(all_items)
    response = BatchEvaluationResponse(
        filename=filename,
        stats=stats,
        items=all_items,
    )
    return response, completed_results
