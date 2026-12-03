"""
Unit Tests for Milestone 3: Completeness, Verdict, Results & Batch Evaluation
==============================================================================
Tests:
  - M3.1 Completeness Judge Agent parsing (complete, partial, incomplete)
  - M3.2 Verdict Agent weighted scoring, overrides, and consolidated reasoning
  - M3.4 Batch Evaluation CSV validation, error isolation, and statistics
"""
from unittest.mock import MagicMock

import pytest

from backend.schemas.models import (
    DimensionScore,
    EvaluationResult,
    EvaluationStatus,
    EvaluationSubmission,
    HallucinationLevel,
    Verdict,
)
from backend.services.batch_service import (
    compute_batch_stats,
    parse_and_validate_csv,
    run_batch_evaluation_sync,
)
from backend.services.gemini_service import GeminiService
from backend.services.verdict_agent import VerdictAgent


class TestM31CompletenessJudge:
    """Tests for M3.1: Completeness Judge Agent."""

    def test_parse_fully_complete_response(self):
        svc = GeminiService()
        raw = (
            "SCORE: 9.5\n"
            "ADDRESSED_ASPECTS:\n"
            "- Defines photosynthesis process\n"
            "- Mentions sunlight, water, and CO2 inputs\n"
            "MISSING_ASPECTS:\n"
            "none\n"
            "EXPLANATION: All key aspects of the question were thoroughly addressed.\n"
            "EVIDENCE_USED: Photosynthesis converts light energy into chemical energy."
        )
        parsed = svc._parse_dimension_response(raw, "completeness")
        assert parsed["score"] == 9.5
        assert len(parsed["addressed_aspects"]) == 2
        assert len(parsed["missing_aspects"]) == 0
        assert "thoroughly addressed" in parsed["explanation"]

    def test_parse_partially_complete_with_omissions(self):
        svc = GeminiService()
        raw = (
            "SCORE: 5.0\n"
            "ADDRESSED_ASPECTS:\n"
            "- Newton's First Law (inertia)\n"
            "MISSING_ASPECTS:\n"
            "- Newton's Second Law (F = ma)\n"
            "- Newton's Third Law (action-reaction)\n"
            "EXPLANATION: Only 1 of 3 laws was explained; two laws are omitted.\n"
            "EVIDENCE_USED: Reference covers all three laws."
        )
        parsed = svc._parse_dimension_response(raw, "completeness")
        assert parsed["score"] == 5.0
        assert len(parsed["addressed_aspects"]) == 1
        assert len(parsed["missing_aspects"]) == 2
        assert any("Second Law" in m for m in parsed["missing_aspects"])


class TestM32VerdictAgent:
    """Tests for M3.2: Verdict Agent & Weighted Evaluation."""

    def _make_result(
        self,
        rel=8.0,
        acc=8.0,
        hal=8.0,
        comp=8.0,
        hal_level=HallucinationLevel.NONE,
        flagged=None,
        missing=None,
    ) -> EvaluationResult:
        return EvaluationResult(
            evaluation_id="v-test",
            status=EvaluationStatus.COMPLETED,
            question="Sample question?",
            ai_response="Sample response.",
            relevance=DimensionScore(dimension="relevance", score=rel, weight=0.25, explanation="rel"),
            accuracy=DimensionScore(dimension="accuracy", score=acc, weight=0.30, explanation="acc"),
            hallucination=DimensionScore(dimension="hallucination", score=hal, weight=0.30, explanation="hal"),
            completeness=DimensionScore(
                dimension="completeness",
                score=comp,
                weight=0.15,
                explanation="comp",
                missing_aspects=missing or [],
            ),
            hallucination_level=hal_level,
            flagged_claims=flagged or [],
        )

    def test_verdict_pass_and_consolidated_reasoning(self):
        agent = VerdictAgent()
        res = self._make_result(rel=9.0, acc=9.0, hal=9.5, comp=8.5)
        decision = agent.evaluate(res)
        assert decision.verdict == Verdict.PASS
        assert decision.verdict_label == "Pass"
        assert decision.overall_score >= 8.5
        assert "Strengths:" in decision.consolidated_reasoning
        assert len(decision.major_issues) == 0

    def test_verdict_needs_improvement(self):
        agent = VerdictAgent()
        res = self._make_result(
            rel=7.0,
            acc=6.0,
            hal=6.5,
            comp=3.5,
            hal_level=HallucinationLevel.MINOR,
            missing=["Omitted second sub-question"],
        )
        decision = agent.evaluate(res)
        assert decision.verdict == Verdict.PARTIAL
        assert decision.verdict_label == "Needs Improvement"
        assert 4.0 <= decision.overall_score < 7.0
        assert any("Missing completeness aspects" in issue for issue in decision.major_issues)

    def test_verdict_critical_accuracy_override_to_fail(self):
        agent = VerdictAgent()
        # High relevance & completeness, but critical accuracy failure (< 2.5)
        res = self._make_result(rel=9.0, acc=1.5, hal=8.0, comp=9.0)
        decision = agent.evaluate(res)
        assert decision.verdict == Verdict.FAIL
        assert decision.verdict_label == "Fail"

    def test_verdict_severe_hallucination_override_to_fail(self):
        agent = VerdictAgent()
        res = self._make_result(
            rel=9.0,
            acc=8.0,
            hal=8.0,
            comp=9.0,
            hal_level=HallucinationLevel.SEVERE,
            flagged=[{"claim": "Fake fact", "status": "fabricated", "reason": "No evidence"}],
        )
        decision = agent.evaluate(res)
        assert decision.verdict == Verdict.FAIL
        assert decision.verdict_label == "Fail"
        assert any("Severe hallucination" in i for i in decision.major_issues)


class TestM34BatchEvaluation:
    """Tests for M3.4: Batch Evaluation Module."""

    def test_parse_valid_and_invalid_csv_rows(self):
        csv_data = (
            "question,ai_response,reference_answer\n"
            "\"What is 2+2?\",\"The answer is 4.\",\"4\"\n"
            "\"Hi\",\"Too short question\",\"\"\n"
            "\"What is Python?\",\"\",\"A programming language\"\n"
        ).encode("utf-8")

        valid_rows, invalid_items = parse_and_validate_csv(csv_data)
        assert len(valid_rows) == 1
        assert valid_rows[0]["row_number"] == 1
        assert len(invalid_items) == 2
        assert invalid_items[0].status == "invalid"
        assert invalid_items[1].status == "invalid"

    def test_parse_missing_required_columns_raises(self):
        csv_data = b"prompt,answer\n\"Hello world?\",\"Hi\"\n"
        with pytest.raises(ValueError, match="question"):
            parse_and_validate_csv(csv_data)

    def test_batch_execution_isolates_failures_and_computes_stats(self):
        csv_data = (
            "question,ai_response,reference_answer\n"
            "\"What is the capital of France?\",\"Paris is the capital.\",\"Paris\"\n"
            "\"Trigger failure row?\",\"Some response\",\"Ref\"\n"
            "\"Bad\",\"\",\"\"\n"
        ).encode("utf-8")

        mock_orch = MagicMock()

        def _fake_eval(sub: EvaluationSubmission) -> EvaluationResult:
            if "Trigger failure" in sub.question:
                raise RuntimeError("Simulated API timeout")
            return EvaluationResult(
                evaluation_id=sub.evaluation_id,
                status=EvaluationStatus.COMPLETED,
                question=sub.question,
                ai_response=sub.ai_response,
                relevance=DimensionScore(dimension="relevance", score=9.0, weight=0.25, explanation="ok"),
                accuracy=DimensionScore(dimension="accuracy", score=9.0, weight=0.30, explanation="ok"),
                hallucination=DimensionScore(dimension="hallucination", score=10.0, weight=0.30, explanation="ok"),
                completeness=DimensionScore(dimension="completeness", score=8.0, weight=0.15, explanation="ok"),
                overall_score=9.15,
                verdict=Verdict.PASS,
                verdict_label="Pass",
                hallucination_level=HallucinationLevel.NONE,
            )

        mock_orch.evaluate.side_effect = _fake_eval

        resp, completed_results = run_batch_evaluation_sync(csv_data, "test.csv", mock_orch)
        assert resp.stats.total_rows == 3
        assert resp.stats.valid_rows == 2
        assert resp.stats.invalid_rows == 1
        assert resp.stats.completed_count == 1
        assert resp.stats.failed_count == 1
        assert resp.stats.pass_count == 1
        assert resp.stats.avg_overall_score == 9.15
        assert resp.stats.hallucination_frequency == 0.0
        assert len(completed_results) == 1
