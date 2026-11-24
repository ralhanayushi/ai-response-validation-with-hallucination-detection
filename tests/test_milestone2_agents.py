"""
Unit Tests for Milestone 2: Evaluation Judge Agents & Validation
===============================================================
Tests:
  - M2.1 Relevance Judge Agent parsing & rubric handling
  - M2.2 Accuracy Judge Agent factual claim extraction
  - M2.3 Hallucination Detection Agent sentence-level claim flagging
  - M2.4 Benchmark testset integrity & orchestrator consistency
"""
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from backend.schemas.models import (
    DimensionScore,
    EvaluationResult,
    EvaluationStatus,
    EvaluationSubmission,
    HallucinationLevel,
    Verdict,
)
from backend.services.gemini_service import GeminiService
from backend.services.evaluation_orchestrator import EvaluationOrchestrator


class TestM21RelevanceJudge:
    """Tests for M2.1: Relevance Judge Agent."""

    def test_parse_relevance_high_score(self):
        svc = GeminiService()
        raw = (
            "SCORE: 9.5\n"
            "EXPLANATION: The response directly and completely answers the question about Paris.\n"
            "EVIDENCE_USED: capital of France, Paris"
        )
        parsed = svc._parse_dimension_response(raw, "relevance")
        assert parsed["score"] == 9.5
        assert "directly and completely" in parsed["explanation"]
        assert "capital of France" in parsed["evidence_used"]

    def test_parse_relevance_off_topic_score(self):
        svc = GeminiService()
        raw = (
            "SCORE: 0.5\n"
            "EXPLANATION: The response talks about baking cookies, which is completely off-topic.\n"
            "EVIDENCE_USED: none"
        )
        parsed = svc._parse_dimension_response(raw, "relevance")
        assert parsed["score"] == 0.5
        assert "off-topic" in parsed["explanation"]


class TestM22AccuracyJudge:
    """Tests for M2.2: Accuracy Judge Agent."""

    def test_parse_accuracy_with_claim_breakdown(self):
        svc = GeminiService()
        raw = (
            "SCORE: 3.0\n"
            "CORRECT_CLAIMS:\n"
            "- Sydney is a large city in Australia.\n"
            "INCORRECT_CLAIMS:\n"
            "- Sydney is the capital of Australia.\n"
            "EXPLANATION: The response incorrectly states that Sydney is the capital; Canberra is the capital.\n"
            "EVIDENCE_USED: Canberra is the capital city of Australia."
        )
        parsed = svc._parse_dimension_response(raw, "accuracy")
        assert parsed["score"] == 3.0
        assert len(parsed["flagged_claims"]) >= 1
        assert "Sydney is the capital" in parsed["flagged_claims"][0]["claim"]

    def test_parse_accuracy_fully_correct(self):
        svc = GeminiService()
        raw = (
            "SCORE: 10.0\n"
            "CORRECT_CLAIMS:\n"
            "- Water is H2O.\n"
            "INCORRECT_CLAIMS:\n"
            "none\n"
            "EXPLANATION: Factually accurate.\n"
            "EVIDENCE_USED: H2O formula"
        )
        parsed = svc._parse_dimension_response(raw, "accuracy")
        assert parsed["score"] == 10.0
        assert len(parsed["flagged_claims"]) == 0


class TestM23HallucinationDetectionAgent:
    """Tests for M2.3: Hallucination Detection Agent."""

    def test_parse_flagged_claims_pipe_syntax(self):
        svc = GeminiService()
        raw = (
            "SCORE: 1.5\n"
            "HALLUCINATION_LEVEL: severe\n"
            "FLAGGED_CLAIMS:\n"
            "- CLAIM: \"Thomas Edison planted a lightbulb on the moon\" | STATUS: fabricated | REASON: \"Edison was not on Apollo 11.\"\n"
            "EXPLANATION: Pervasive historical fabrication detected in the response.\n"
            "EVIDENCE_USED: Apollo 11 crew: Armstrong, Aldrin, Collins."
        )
        parsed = svc._parse_dimension_response(raw, "hallucination")
        assert parsed["score"] == 1.5
        assert len(parsed["flagged_claims"]) == 1
        claim = parsed["flagged_claims"][0]
        assert "Thomas Edison" in claim["claim"]
        assert claim["status"] == "fabricated"
        assert "Edison was not on Apollo 11" in claim["reason"]

    def test_parse_no_hallucinations(self):
        svc = GeminiService()
        raw = (
            "SCORE: 10.0\n"
            "HALLUCINATION_LEVEL: none\n"
            "FLAGGED_CLAIMS:\n"
            "none detected\n"
            "EXPLANATION: All statements verified against the reference text.\n"
            "EVIDENCE_USED: Paris is the capital."
        )
        parsed = svc._parse_dimension_response(raw, "hallucination")
        assert parsed["score"] == 10.0
        assert len(parsed["flagged_claims"]) == 0


class TestM24ConsistencyAndBenchmark:
    """Tests for M2.4: Consistency & Benchmark Dataset."""

    def test_benchmark_testset_file_validity(self):
        testset_path = Path(__file__).parent.parent / "data" / "benchmark_testset.json"
        assert testset_path.exists(), "Benchmark testset file must exist"

        with open(testset_path, "r", encoding="utf-8") as f:
            cases = json.load(f)

        assert len(cases) >= 10, "Should have at least 10 curated benchmark test cases"

        categories = {c["category"] for c in cases}
        assert "fully_correct" in categories
        assert "factually_incorrect" in categories
        assert "partially_correct" in categories
        assert "irrelevant_off_topic" in categories

        for case in cases:
            assert "id" in case
            assert "question" in case
            assert "ai_response" in case
            assert "expected_verdict" in case
            assert case["expected_verdict"] in ["PASS", "PARTIAL", "FAIL"]

    def test_severe_hallucination_overrides_verdict_to_fail(self):
        orchestrator = EvaluationOrchestrator.__new__(EvaluationOrchestrator)
        result = EvaluationResult(
            evaluation_id="test-123",
            status=EvaluationStatus.COMPLETED,
            question="Who landed on the moon?",
            ai_response="Thomas Edison landed on Mars.",
            overall_score=8.5,  # Artificially high score
            hallucination_level=HallucinationLevel.SEVERE,
        )
        verdict = orchestrator._determine_verdict(result)
        assert verdict == Verdict.FAIL, "Severe hallucination must override verdict to FAIL"
