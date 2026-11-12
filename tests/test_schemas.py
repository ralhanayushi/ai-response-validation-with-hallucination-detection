"""
Tests for Pydantic schemas and input validation (M1.3).
"""
import pytest
from pydantic import ValidationError
from backend.schemas.models import EvaluationSubmission, EvaluationStatus, Verdict, DimensionScore


class TestEvaluationSubmission:
    def test_valid_minimal(self):
        s = EvaluationSubmission(
            question="What is 2+2?",
            ai_response="The answer is 4.",
        )
        assert s.question == "What is 2+2?"
        assert s.evaluation_id != ""

    def test_valid_full(self):
        s = EvaluationSubmission(
            question="What is 2+2?",
            ai_response="4",
            reference_answer="The answer is 4",
            source_document="Mathematics: 2+2=4",
        )
        assert s.reference_answer == "The answer is 4"
        assert s.source_document == "Mathematics: 2+2=4"

    def test_question_too_short_raises(self):
        with pytest.raises(ValidationError):
            EvaluationSubmission(question="Hi", ai_response="test response here")

    def test_question_whitespace_stripped(self):
        s = EvaluationSubmission(
            question="  What is the sky?  ",
            ai_response="The sky is blue.",
        )
        assert s.question == "What is the sky?"

    def test_empty_ai_response_raises(self):
        with pytest.raises(ValidationError):
            EvaluationSubmission(question="What is 2+2?", ai_response="")

    def test_unique_evaluation_ids(self):
        s1 = EvaluationSubmission(question="Question one here?", ai_response="Answer.")
        s2 = EvaluationSubmission(question="Question two here?", ai_response="Answer.")
        assert s1.evaluation_id != s2.evaluation_id

    def test_optional_fields_default_none(self):
        s = EvaluationSubmission(question="What is ML?", ai_response="Machine Learning is a field.")
        assert s.reference_answer is None
        assert s.source_document is None


class TestDimensionScore:
    def test_valid_score(self):
        d = DimensionScore(
            dimension="relevance", score=8.5, weight=0.25,
            explanation="Good", evidence=[]
        )
        assert d.score == 8.5

    def test_score_out_of_range_raises(self):
        with pytest.raises(ValidationError):
            DimensionScore(dimension="accuracy", score=11.0, weight=0.25, explanation="x")

    def test_negative_score_raises(self):
        with pytest.raises(ValidationError):
            DimensionScore(dimension="accuracy", score=-1.0, weight=0.25, explanation="x")


class TestEnums:
    def test_verdict_values(self):
        assert Verdict.PASS.value == "PASS"
        assert Verdict.FAIL.value == "FAIL"
        assert Verdict.PARTIAL.value == "PARTIAL"

    def test_status_values(self):
        assert EvaluationStatus.PENDING.value == "pending"
        assert EvaluationStatus.COMPLETED.value == "completed"
