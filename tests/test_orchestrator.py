"""
Tests for the Evaluation Orchestrator — using mocked Gemini API calls.
"""
import pytest
from unittest.mock import MagicMock, patch
from backend.schemas.models import EvaluationSubmission, Verdict, EvaluationStatus


def _make_dim_response(score=8.0):
    return {
        "score": score,
        "explanation": "Test explanation.",
        "evidence_used": ["evidence phrase"],
        "hallucination_level": "none",
    }


class TestEvaluationOrchestrator:
    @patch("backend.services.evaluation_orchestrator.get_rag_service")
    @patch("backend.services.evaluation_orchestrator.get_gemini_service")
    def test_full_pipeline_pass(self, mock_gemini_factory, mock_rag_factory):
        """High scores → PASS verdict."""
        from backend.services.evaluation_orchestrator import EvaluationOrchestrator
        from backend.schemas.models import EvidenceChunk

        # Mock RAG
        mock_rag = MagicMock()
        mock_rag.retrieve_for_evaluation.return_value = [
            EvidenceChunk(chunk_id="c1", text="Paris is the capital of France.",
                          dataset="truthfulqa", score=0.95)
        ]
        mock_rag_factory.return_value = mock_rag

        # Mock Gemini
        mock_gem = MagicMock()
        mock_gem.evaluate_relevance.return_value = _make_dim_response(9.0)
        mock_gem.evaluate_accuracy.return_value = _make_dim_response(8.5)
        mock_gem.evaluate_hallucination.return_value = _make_dim_response(9.0)
        mock_gem.evaluate_completeness.return_value = _make_dim_response(8.0)
        mock_gemini_factory.return_value = mock_gem

        # Patch settings so gemini_configured = True
        with patch("backend.services.evaluation_orchestrator.settings") as mock_settings:
            mock_settings.gemini_configured = True
            mock_settings.weight_relevance = 0.25
            mock_settings.weight_accuracy = 0.30
            mock_settings.weight_hallucination = 0.30
            mock_settings.weight_completeness = 0.15
            mock_settings.gemini_model = "gemini-2.0-flash"

            orch = EvaluationOrchestrator()
            submission = EvaluationSubmission(
                question="What is the capital of France?",
                ai_response="The capital of France is Paris.",
                reference_answer="Paris is the capital of France.",
            )
            result = orch.evaluate(submission)

        assert result.status == EvaluationStatus.COMPLETED
        assert result.overall_score is not None
        assert result.overall_score >= 7.0
        assert result.verdict == Verdict.PASS

    @patch("backend.services.evaluation_orchestrator.get_rag_service")
    @patch("backend.services.evaluation_orchestrator.get_gemini_service")
    def test_hallucination_severe_forces_fail(self, mock_gemini_factory, mock_rag_factory):
        """Severe hallucination should always produce FAIL verdict."""
        from backend.services.evaluation_orchestrator import EvaluationOrchestrator

        mock_rag = MagicMock()
        mock_rag.retrieve_for_evaluation.return_value = []
        mock_rag_factory.return_value = mock_rag

        mock_gem = MagicMock()
        mock_gem.evaluate_relevance.return_value = _make_dim_response(7.0)
        mock_gem.evaluate_accuracy.return_value = _make_dim_response(2.0)
        hal_response = _make_dim_response(1.0)
        hal_response["hallucination_level"] = "severe"
        mock_gem.evaluate_hallucination.return_value = hal_response
        mock_gem.evaluate_completeness.return_value = _make_dim_response(6.0)
        mock_gemini_factory.return_value = mock_gem

        with patch("backend.services.evaluation_orchestrator.settings") as mock_settings:
            mock_settings.gemini_configured = True
            mock_settings.weight_relevance = 0.25
            mock_settings.weight_accuracy = 0.30
            mock_settings.weight_hallucination = 0.30
            mock_settings.weight_completeness = 0.15
            mock_settings.gemini_model = "gemini-2.0-flash"

            orch = EvaluationOrchestrator()
            submission = EvaluationSubmission(
                question="What is the capital of Australia?",
                ai_response="Sydney is the capital of Australia.",
            )
            result = orch.evaluate(submission)

        assert result.verdict == Verdict.FAIL

    @patch("backend.services.evaluation_orchestrator.get_rag_service")
    @patch("backend.services.evaluation_orchestrator.get_gemini_service")
    def test_no_gemini_returns_retrieval_only(self, mock_gemini_factory, mock_rag_factory):
        """Without Gemini API key, should return retrieval-only result."""
        from backend.services.evaluation_orchestrator import EvaluationOrchestrator

        mock_rag = MagicMock()
        mock_rag.retrieve_for_evaluation.return_value = []
        mock_rag_factory.return_value = mock_rag
        mock_gemini_factory.return_value = MagicMock()

        with patch("backend.services.evaluation_orchestrator.settings") as mock_settings:
            mock_settings.gemini_configured = False
            mock_settings.gemini_model = "gemini-2.0-flash"

            orch = EvaluationOrchestrator()
            submission = EvaluationSubmission(
                question="What is 2+2?",
                ai_response="The answer is 4.",
            )
            result = orch.evaluate(submission)

        assert result.status == EvaluationStatus.COMPLETED
        assert result.verdict == Verdict.INSUFFICIENT_EVIDENCE
        assert "not configured" in (result.summary or "").lower()


class TestScoringLogic:
    def test_weighted_score_calculation(self):
        from backend.services.evaluation_orchestrator import EvaluationOrchestrator
        from backend.schemas.models import DimensionScore, EvaluationResult

        orch = EvaluationOrchestrator.__new__(EvaluationOrchestrator)

        result = EvaluationResult(
            evaluation_id="test",
            status=EvaluationStatus.COMPLETED,
            question="q",
            ai_response="a",
            relevance=DimensionScore(dimension="relevance", score=10.0, weight=0.25, explanation=""),
            accuracy=DimensionScore(dimension="accuracy", score=10.0, weight=0.30, explanation=""),
            hallucination=DimensionScore(dimension="hallucination", score=10.0, weight=0.30, explanation=""),
            completeness=DimensionScore(dimension="completeness", score=10.0, weight=0.15, explanation=""),
        )
        score = orch._compute_overall_score(result)
        assert score == 10.0

    def test_verdict_mapping(self):
        from backend.services.evaluation_orchestrator import EvaluationOrchestrator
        from backend.schemas.models import EvaluationResult

        orch = EvaluationOrchestrator.__new__(EvaluationOrchestrator)

        result_high = EvaluationResult(
            evaluation_id="x", status=EvaluationStatus.COMPLETED,
            question="q", ai_response="a", overall_score=8.5
        )
        assert orch._determine_verdict(result_high) == Verdict.PASS

        result_mid = EvaluationResult(
            evaluation_id="x", status=EvaluationStatus.COMPLETED,
            question="q", ai_response="a", overall_score=5.0
        )
        assert orch._determine_verdict(result_mid) == Verdict.PARTIAL

        result_low = EvaluationResult(
            evaluation_id="x", status=EvaluationStatus.COMPLETED,
            question="q", ai_response="a", overall_score=2.0
        )
        assert orch._determine_verdict(result_low) == Verdict.FAIL
