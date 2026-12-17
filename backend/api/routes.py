"""
FastAPI Routes — All API endpoints for the AI Response Validation System.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Response, UploadFile, File
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, desc

from backend.config import get_settings
from backend.database.db import EvaluationRecord, get_db
from backend.schemas.models import (
    BatchEvaluationResponse,
    EvaluationResult,
    EvaluationStatus,
    EvaluationSubmission,
    HealthResponse,
    KBStatsResponse,
    PaginatedEvaluations,
    RetrievalRequest,
    SubmissionResponse,
)
from backend.services.batch_service import run_batch_evaluation_sync
from backend.services.evaluation_orchestrator import get_orchestrator
from backend.services.kb_ingestion_service import build_knowledge_base, get_kb_status
from backend.services.pdf_report_service import generate_batch_pdf_report
from backend.services.rag_retrieval_service import get_rag_service
from backend.services.vector_store_service import get_vector_store

logger = logging.getLogger(__name__)
settings = get_settings()
router = APIRouter(prefix="/api/v1")


# ──────────────────── Health ──────────────────────────────────

@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """System health and configuration check."""
    vs = get_vector_store()
    return HealthResponse(
        status="healthy",
        service="AI Response Validation System",
        gemini_configured=settings.gemini_configured,
        kb_indexed=vs.count() > 0,
        kb_chunk_count=vs.count(),
        model=settings.gemini_model,
    )


# ──────────────────── Evaluation Submission (M1.3) ───────────

@router.post("/evaluate", response_model=SubmissionResponse, tags=["Evaluation"])
async def submit_evaluation(
    submission: EvaluationSubmission,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
):
    """
    Submit an AI response for evaluation.
    Accepts question, AI response, and optional reference answer / source document.
    Returns evaluation_id immediately; processing runs in background.
    """
    # Validate
    if not submission.question.strip():
        raise HTTPException(status_code=422, detail="Question cannot be empty.")
    if not submission.ai_response.strip():
        raise HTTPException(status_code=422, detail="AI response cannot be empty.")

    # Persist the submission
    record = EvaluationRecord(
        evaluation_id=submission.evaluation_id,
        status=EvaluationStatus.PENDING.value,
        question=submission.question,
        ai_response=submission.ai_response,
        reference_answer=submission.reference_answer,
        has_source_document=1 if submission.source_document else 0,
        submitted_at=submission.submitted_at,
    )
    db.add(record)
    await db.commit()

    # Schedule background evaluation
    background_tasks.add_task(
        _run_evaluation_background, submission, submission.evaluation_id
    )

    return SubmissionResponse(
        evaluation_id=submission.evaluation_id,
        status=EvaluationStatus.PENDING,
        message="Evaluation submitted successfully. Use GET /evaluate/{id} to poll results.",
    )


@router.post("/evaluate/sync", response_model=EvaluationResult, tags=["Evaluation"])
async def submit_evaluation_sync(
    submission: EvaluationSubmission,
    db: AsyncSession = Depends(get_db),
):
    """
    Submit and immediately evaluate (synchronous). Best for small inputs.
    """
    orchestrator = get_orchestrator()
    try:
        result = orchestrator.evaluate(submission)
        await _save_result(db, result)
        return result
    except Exception as exc:
        logger.error("Sync evaluation failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/evaluate/{evaluation_id}", response_model=EvaluationResult, tags=["Evaluation"])
async def get_evaluation_result(evaluation_id: str, db: AsyncSession = Depends(get_db)):
    """Get the result of a submitted evaluation by ID."""
    record = await db.execute(
        select(EvaluationRecord).where(EvaluationRecord.evaluation_id == evaluation_id)
    )
    row = record.scalar_one_or_none()
    if not row:
        raise HTTPException(status_code=404, detail="Evaluation not found.")

    if row.result_json:
        return EvaluationResult(**json.loads(row.result_json))

    # Return partial status
    return EvaluationResult(
        evaluation_id=row.evaluation_id,
        status=EvaluationStatus(row.status),
        question=row.question,
        ai_response=row.ai_response,
        submitted_at=row.submitted_at,
        error=row.error,
    )


@router.get("/evaluations", response_model=PaginatedEvaluations, tags=["Evaluation"])
async def list_evaluations(
    page: int = 1,
    page_size: int = 20,
    db: AsyncSession = Depends(get_db),
):
    """List all past evaluations (paginated)."""
    offset = (page - 1) * page_size
    rows = await db.execute(
        select(EvaluationRecord).order_by(desc(EvaluationRecord.submitted_at))
        .offset(offset).limit(page_size)
    )
    records = rows.scalars().all()

    items = []
    for row in records:
        if row.result_json:
            items.append(EvaluationResult(**json.loads(row.result_json)))
        else:
            items.append(EvaluationResult(
                evaluation_id=row.evaluation_id,
                status=EvaluationStatus(row.status),
                question=row.question,
                ai_response=row.ai_response,
                submitted_at=row.submitted_at,
            ))

    total_count = await db.execute(select(EvaluationRecord))
    total = len(total_count.scalars().all())

    return PaginatedEvaluations(items=items, total=total, page=page, page_size=page_size)


# ──────────────────── Knowledge Base (M1.4) ──────────────────

@router.post("/kb/build", tags=["Knowledge Base"])
async def build_kb(
    force_reindex: bool = False,
    background_tasks: BackgroundTasks = BackgroundTasks(),
):
    """
    Trigger knowledge base build from TruthfulQA and SQuAD.
    Set force_reindex=true to delete and rebuild from scratch.
    """
    background_tasks.add_task(build_knowledge_base, force_reindex=force_reindex)
    return {"message": "Knowledge base build started in background.", "force_reindex": force_reindex}


@router.post("/kb/build/sync", tags=["Knowledge Base"])
async def build_kb_sync(force_reindex: bool = False):
    """Synchronously build knowledge base (blocks until done). Use for testing."""
    try:
        result = build_knowledge_base(force_reindex=force_reindex)
        return {"message": "Knowledge base built successfully.", **result}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/kb/stats", response_model=KBStatsResponse, tags=["Knowledge Base"])
async def kb_stats():
    """Get current knowledge base statistics."""
    stats = get_kb_status()
    return KBStatsResponse(**stats)


@router.post("/kb/retrieve", tags=["Knowledge Base"])
async def retrieve_evidence(request: RetrievalRequest):
    """Retrieve relevant knowledge base chunks for a question."""
    rag = get_rag_service()
    if get_vector_store().count() == 0:
        raise HTTPException(
            status_code=503,
            detail="Knowledge base is empty. Please build it first via POST /kb/build/sync."
        )
    chunks = rag.retrieve(request.question, top_k=request.top_k, dataset_filter=request.dataset_filter)
    return {"question": request.question, "chunks": [c.model_dump() for c in chunks]}


# ──────────────────── File Upload Support ─────────────────────

@router.post("/evaluate/upload", tags=["Evaluation"])
async def evaluate_with_document(
    question: str,
    ai_response: str,
    reference_answer: str | None = None,
    document: UploadFile | None = File(None),
    db: AsyncSession = Depends(get_db),
):
    """
    Submit evaluation with an optional uploaded source document (PDF or TXT).
    """
    source_text = None
    if document:
        if document.size and document.size > settings.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds maximum size of {settings.max_upload_size_mb} MB."
            )
        content = await document.read()
        filename = document.filename or ""
        if filename.lower().endswith(".pdf"):
            try:
                import fitz
                pdf = fitz.open(stream=content, filetype="pdf")
                source_text = "\n".join(page.get_text() for page in pdf)
            except Exception as exc:
                raise HTTPException(status_code=422, detail=f"Could not parse PDF: {exc}")
        else:
            try:
                source_text = content.decode("utf-8", errors="ignore")
            except Exception:
                raise HTTPException(status_code=422, detail="Could not decode uploaded file.")

    submission = EvaluationSubmission(
        question=question,
        ai_response=ai_response,
        reference_answer=reference_answer,
        source_document=source_text,
    )
    orchestrator = get_orchestrator()
    result = orchestrator.evaluate(submission)
    await _save_result(db, result)
    return result


# ──────────────────── Batch Evaluation (M3.4) ─────────────────

@router.post("/evaluate/batch", response_model=BatchEvaluationResponse, tags=["Evaluation"])
async def evaluate_batch_csv(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
):
    """
    Upload a CSV of question-answer pairs (columns: question, ai_response,
    optional reference_answer, optional source_document) and evaluate all valid rows.
    """
    filename = file.filename or "batch.csv"
    if not filename.lower().endswith(".csv"):
        raise HTTPException(status_code=422, detail="Only .csv files are supported for batch evaluation.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=422, detail="Uploaded CSV file is empty.")

    orchestrator = get_orchestrator()
    try:
        batch_response, completed_results = run_batch_evaluation_sync(
            csv_bytes=content,
            filename=filename,
            orchestrator=orchestrator,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    for res in completed_results:
        await _save_result(db, res)

    return batch_response


@router.post("/evaluate/batch/report/pdf", tags=["Evaluation"])
async def export_batch_pdf_report(batch: BatchEvaluationResponse):
    """
    Generate and download a structured PDF evaluation summary report (M4.2)
    from a BatchEvaluationResponse payload.
    """
    try:
        pdf_bytes = generate_batch_pdf_report(batch)
    except Exception as exc:
        logger.error("PDF report generation failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"PDF generation failed: {exc}")

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="spectra_report_{batch.batch_id}.pdf"'
        },
    )


# ──────────────────── Background Helpers ──────────────────────

async def _run_evaluation_background(submission: EvaluationSubmission, evaluation_id: str):
    """Run evaluation in background and persist result."""
    from backend.database.db import AsyncSessionLocal
    orchestrator = get_orchestrator()
    async with AsyncSessionLocal() as db:
        # Mark as processing
        rows = await db.execute(
            select(EvaluationRecord).where(EvaluationRecord.evaluation_id == evaluation_id)
        )
        record = rows.scalar_one_or_none()
        if record:
            record.status = EvaluationStatus.PROCESSING.value
            await db.commit()

        try:
            result = orchestrator.evaluate(submission)
            await _save_result(db, result)
        except Exception as exc:
            logger.error("Background evaluation error for %s: %s", evaluation_id, exc)
            if record:
                record.status = EvaluationStatus.FAILED.value
                record.error = str(exc)[:500]
                await db.commit()


async def _save_result(db: AsyncSession, result: EvaluationResult):
    """Persist a completed EvaluationResult to the database."""
    rows = await db.execute(
        select(EvaluationRecord).where(EvaluationRecord.evaluation_id == result.evaluation_id)
    )
    record = rows.scalar_one_or_none()
    if not record:
        record = EvaluationRecord(evaluation_id=result.evaluation_id)
        db.add(record)

    record.status = result.status.value
    record.question = result.question
    record.ai_response = result.ai_response
    if result.relevance:
        record.relevance_score = result.relevance.score
    if result.accuracy:
        record.accuracy_score = result.accuracy.score
    if result.hallucination:
        record.hallucination_score = result.hallucination.score
    if result.completeness:
        record.completeness_score = result.completeness.score
    record.overall_score = result.overall_score
    record.verdict = result.verdict.value if result.verdict else None
    record.hallucination_level = result.hallucination_level.value if result.hallucination_level else None
    record.summary = result.summary
    record.result_json = result.model_dump_json()
    record.model_used = result.model_used
    record.completed_at = result.completed_at
    record.error = result.error

    await db.commit()
