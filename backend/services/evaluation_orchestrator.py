"""
Evaluation Orchestrator
========================
Coordinates the multi-agent evaluation pipeline:
  1. RAG retrieval of relevant evidence
  2. Relevance Judge Agent
  3. Accuracy Judge Agent
  4. Hallucination Detection Agent
  5. Completeness Judge Agent
  6. Verdict & Scoring aggregation
"""
from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Any

from backend.config import get_settings
from backend.schemas.models import (
    DimensionScore,
    EvaluationResult,
    EvaluationStatus,
    EvaluationSubmission,
    HallucinationLevel,
    Verdict,
)
from backend.services.gemini_service import get_gemini_service
from backend.services.rag_retrieval_service import get_rag_service

logger = logging.getLogger(__name__)
settings = get_settings()


class EvaluationOrchestrator:
    """
    Orchestrates the full AI response evaluation pipeline.
    Coordinates RAG retrieval and all judge agents.
    """

    def __init__(self):
        self._rag = get_rag_service()
        self._gemini = get_gemini_service()

    def evaluate(self, submission: EvaluationSubmission) -> EvaluationResult:
        """
        Run the complete evaluation pipeline for a submission.
        Returns a fully populated EvaluationResult.
        """
        logger.info("Starting evaluation: %s", submission.evaluation_id)

        result = EvaluationResult(
            evaluation_id=submission.evaluation_id,
            status=EvaluationStatus.PROCESSING,
            question=submission.question,
            ai_response=submission.ai_response,
            has_reference_answer=bool(submission.reference_answer),
            has_source_document=bool(submission.source_document),
            submitted_at=submission.submitted_at,
            model_used=settings.gemini_model,
        )

        # ── Step 1: RAG Retrieval ──────────────────────────────────
        try:
            evidence_chunks = self._rag.retrieve_for_evaluation(
                question=submission.question,
                ai_response=submission.ai_response,
            )
            result.retrieved_evidence = evidence_chunks
            evidence_texts = [c.text for c in evidence_chunks]
            logger.info("Retrieved %d evidence chunks.", len(evidence_chunks))
        except Exception as exc:
            logger.error("RAG retrieval failed: %s", exc)
            evidence_texts = []

        # If Gemini is not configured, return a retrieval-only result
        if not settings.gemini_configured:
            logger.warning("Gemini not configured. Returning retrieval-only result.")
            result.status = EvaluationStatus.COMPLETED
            result.summary = (
                "Gemini API key not configured. Retrieval completed but LLM-based "
                "scoring is unavailable. Please add GEMINI_API_KEY to .env."
            )
            result.verdict = Verdict.INSUFFICIENT_EVIDENCE
            result.completed_at = datetime.utcnow()
            return result

        # ── Step 2-5: Sequential Execution of 4 Judge Agents ─────
        # Sequential (not parallel) to avoid simultaneous Gemini API calls
        # that cause rate-limit errors and return all-zero scores.
        DELAY = 1.0  # seconds between calls to respect rate limits

        # -- Relevance Agent --
        try:
            rel = self._gemini.evaluate_relevance(
                submission.question, submission.ai_response, evidence_texts
            )
            result.relevance = DimensionScore(
                dimension="relevance",
                score=rel["score"],
                weight=settings.weight_relevance,
                explanation=rel["explanation"],
                evidence=rel.get("evidence_used", []),
            )
        except Exception as exc:
            logger.error("Relevance judge failed: %s", exc)
            result.relevance = self._fallback_score("relevance", settings.weight_relevance, str(exc))
        time.sleep(DELAY)

        # -- Accuracy Agent --
        try:
            acc = self._gemini.evaluate_accuracy(
                submission.question, submission.ai_response,
                submission.reference_answer, evidence_texts,
            )
            result.accuracy = DimensionScore(
                dimension="accuracy",
                score=acc["score"],
                weight=settings.weight_accuracy,
                explanation=acc["explanation"],
                evidence=acc.get("evidence_used", []),
                flagged_claims=acc.get("flagged_claims", []),
            )
        except Exception as exc:
            logger.error("Accuracy judge failed: %s", exc)
            result.accuracy = self._fallback_score("accuracy", settings.weight_accuracy, str(exc))
        time.sleep(DELAY)

        # -- Hallucination Agent --
        try:
            hal = self._gemini.evaluate_hallucination(
                submission.question, submission.ai_response,
                evidence_texts, submission.reference_answer,
            )
            flagged = hal.get("flagged_claims", [])
            result.flagged_claims = flagged
            result.hallucination = DimensionScore(
                dimension="hallucination",
                score=hal["score"],
                weight=settings.weight_hallucination,
                explanation=hal["explanation"],
                evidence=hal.get("evidence_used", []),
                flagged_claims=flagged,
            )
            level_str = hal.get("hallucination_level", "none")
            try:
                result.hallucination_level = HallucinationLevel(level_str)
            except ValueError:
                result.hallucination_level = HallucinationLevel.NONE
        except Exception as exc:
            logger.error("Hallucination agent failed: %s", exc)
            result.hallucination = self._fallback_score("hallucination", settings.weight_hallucination, str(exc))
            result.hallucination_level = HallucinationLevel.NONE
        time.sleep(DELAY)

        # -- Completeness Agent --
        try:
            comp = self._gemini.evaluate_completeness(
                submission.question, submission.ai_response,
                submission.reference_answer, evidence_texts,
            )
            result.completeness = DimensionScore(
                dimension="completeness",
                score=comp["score"],
                weight=settings.weight_completeness,
                explanation=comp["explanation"],
                evidence=comp.get("evidence_used", []),
            )
        except Exception as exc:
            logger.error("Completeness judge failed: %s", exc)
            result.completeness = self._fallback_score("completeness", settings.weight_completeness, str(exc))

        # ── Step 6: Scoring & Verdict ──────────────────────────────
        result.overall_score = self._compute_overall_score(result)
        result.verdict = self._determine_verdict(result)
        result.summary = self._generate_summary(result)

        result.status = EvaluationStatus.COMPLETED
        result.completed_at = datetime.utcnow()
        logger.info(
            "Evaluation %s complete. Score: %.2f, Verdict: %s",
            submission.evaluation_id, result.overall_score, result.verdict,
        )
        return result

    # ── Helpers ───────────────────────────────────────────────────

    def _compute_overall_score(self, result: EvaluationResult) -> float:
        """Weighted average of all dimension scores, skipping failed agents."""
        total_weight = 0.0
        weighted_sum = 0.0
        for dim in [result.relevance, result.accuracy, result.hallucination, result.completeness]:
            if dim:
                # Skip dimensions where the agent failed (fallback explanation marker)
                if "Agent temporarily unavailable" in (dim.explanation or ""):
                    logger.warning("Skipping failed dimension '%s' from score calculation.", dim.dimension)
                    continue
                weighted_sum += dim.score * dim.weight
                total_weight += dim.weight
        if total_weight == 0:
            return 0.0
        return round(weighted_sum / total_weight, 2)

    def _determine_verdict(self, result: EvaluationResult) -> Verdict:
        """Map overall score to a verdict."""
        score = result.overall_score or 0.0
        # Severe hallucination always fails
        if result.hallucination_level == HallucinationLevel.SEVERE:
            return Verdict.FAIL
        if score >= 7.0:
            return Verdict.PASS
        elif score >= 4.0:
            return Verdict.PARTIAL
        else:
            return Verdict.FAIL

    def _generate_summary(self, result: EvaluationResult) -> str:
        """Build a concise human-readable summary of the evaluation."""
        parts = [
            f"Overall Score: {result.overall_score}/10 — Verdict: {result.verdict}",
        ]
        for dim in [result.relevance, result.accuracy, result.hallucination, result.completeness]:
            if dim:
                parts.append(f"• {dim.dimension.capitalize()}: {dim.score}/10 — {dim.explanation[:120]}")
        if result.hallucination_level:
            parts.append(f"• Hallucination Level: {result.hallucination_level.value.upper()}")
        if result.flagged_claims:
            parts.append(f"• Flagged Hallucinated Claims: {len(result.flagged_claims)} statement(s) identified")
        return "\n".join(parts)

    @staticmethod
    def _fallback_score(dimension: str, weight: float, error: str) -> DimensionScore:
        """Return a neutral score when an agent fails — never 0.0 to avoid punishing the overall score."""
        return DimensionScore(
            dimension=dimension,
            score=5.0,  # Neutral mid-point; excluded from calculation if skipping is enabled
            weight=weight,
            explanation=f"Agent temporarily unavailable: {error[:200]}",
            evidence=[],
        )


_orchestrator: EvaluationOrchestrator | None = None


def get_orchestrator() -> EvaluationOrchestrator:
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = EvaluationOrchestrator()
    return _orchestrator
