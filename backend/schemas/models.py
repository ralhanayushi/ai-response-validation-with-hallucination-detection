"""
Pydantic v2 schemas for all API data models.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


# ─────────────────────────── Enums ────────────────────────────

class EvaluationStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class Verdict(str, Enum):
    PASS = "PASS"
    PARTIAL = "PARTIAL"
    FAIL = "FAIL"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class HallucinationLevel(str, Enum):
    NONE = "none"
    MINOR = "minor"
    MODERATE = "moderate"
    SEVERE = "severe"


# ─────────────────────── Input Models ─────────────────────────

class EvaluationSubmission(BaseModel):
    """Primary input submitted by the user for evaluation."""
    question: str = Field(..., min_length=5, max_length=4000,
                          description="The question posed to the AI system.")
    ai_response: str = Field(..., min_length=1, max_length=16000,
                             description="The AI-generated response to evaluate.")
    reference_answer: str | None = Field(None, max_length=8000,
                                         description="Optional ground-truth reference answer.")
    source_document: str | None = Field(None, max_length=32000,
                                        description="Optional source document / context text.")
    evaluation_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    submitted_at: datetime = Field(default_factory=datetime.utcnow)

    @field_validator("question", "ai_response", mode="before")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        return v.strip() if isinstance(v, str) else v


class RetrievalRequest(BaseModel):
    """Request to retrieve relevant KB chunks for a question."""
    question: str = Field(..., min_length=5, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)
    dataset_filter: str | None = None


# ─────────────────────── Scoring Models ───────────────────────

class DimensionScore(BaseModel):
    """Score for a single evaluation dimension."""
    dimension: str
    score: float = Field(..., ge=0.0, le=10.0)
    weight: float = Field(..., ge=0.0, le=1.0)
    explanation: str
    evidence: list[str] = Field(default_factory=list)
    flagged_claims: list[dict[str, str]] = Field(
        default_factory=list,
        description="Detailed claim-level analysis (e.g. claim, status, reason)"
    )
    addressed_aspects: list[str] = Field(
        default_factory=list,
        description="Aspects or sub-questions adequately covered (Completeness Judge)."
    )
    missing_aspects: list[str] = Field(
        default_factory=list,
        description="Specific omissions or unanswered aspects (Completeness Judge)."
    )


class EvidenceChunk(BaseModel):
    """A retrieved knowledge base chunk used as evidence."""
    chunk_id: str
    text: str
    dataset: str
    question: str | None = None
    answer: str | None = None
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvaluationResult(BaseModel):
    """Full structured result of an evaluation."""
    evaluation_id: str
    status: EvaluationStatus
    question: str
    ai_response: str

    # Scores per dimension
    relevance: DimensionScore | None = None
    accuracy: DimensionScore | None = None
    hallucination: DimensionScore | None = None
    completeness: DimensionScore | None = None

    # Aggregate
    overall_score: float | None = Field(None, ge=0.0, le=10.0)
    verdict: Verdict | None = None
    verdict_label: str | None = Field(
        None,
        description="Display verdict label: Pass, Needs Improvement, or Fail",
    )
    hallucination_level: HallucinationLevel | None = None
    flagged_claims: list[dict[str, str]] = Field(
        default_factory=list,
        description="Specific hallucinated or unsupported claims detected"
    )
    major_issues: list[str] = Field(
        default_factory=list,
        description="Critical issues and weaknesses identified across all dimensions."
    )
    consolidated_reasoning: str | None = Field(
        None,
        description="Consolidated multi-agent reasoning summary from the Verdict Agent."
    )
    summary: str | None = None

    # Evidence
    retrieved_evidence: list[EvidenceChunk] = Field(default_factory=list)
    has_reference_answer: bool = False
    has_source_document: bool = False

    # Meta
    submitted_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: datetime | None = None
    model_used: str | None = None
    error: str | None = None


# ─────────────────────── API Response Models ──────────────────

class SubmissionResponse(BaseModel):
    evaluation_id: str
    status: EvaluationStatus
    message: str


class HealthResponse(BaseModel):
    status: str
    service: str
    gemini_configured: bool
    kb_indexed: bool
    kb_chunk_count: int
    model: str


class KBStatsResponse(BaseModel):
    total_chunks: int
    datasets: dict[str, int]
    embedding_model: str
    collection_name: str


class PaginatedEvaluations(BaseModel):
    items: list[EvaluationResult]
    total: int
    page: int
    page_size: int


# ─────────────────────── Batch Evaluation Models (M3.4) ───────

class BatchItemResult(BaseModel):
    """Single row outcome within a batch evaluation."""
    row_number: int
    evaluation_id: str | None = None
    question: str
    ai_response: str
    reference_answer: str | None = None
    status: str = Field(..., description="completed, failed, or invalid")
    error: str | None = None
    result: EvaluationResult | None = None


class BatchSummaryStats(BaseModel):
    """Aggregated statistics across a completed batch evaluation."""
    total_rows: int
    valid_rows: int
    invalid_rows: int
    completed_count: int
    failed_count: int
    pass_count: int
    needs_improvement_count: int
    fail_count: int
    avg_overall_score: float
    avg_relevance: float
    avg_accuracy: float
    avg_hallucination: float
    avg_completeness: float
    hallucination_frequency: float = Field(
        ...,
        description="Percentage (0-100) of completed items with detected hallucinations.",
    )


class BatchEvaluationResponse(BaseModel):
    """Full response returned by the batch evaluation endpoint."""
    batch_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    filename: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
    stats: BatchSummaryStats
    items: list[BatchItemResult]
