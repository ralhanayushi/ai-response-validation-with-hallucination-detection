"""
Pytest configuration and shared fixtures.
"""
import sys
import pytest
from pathlib import Path

# Project root on path
sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture
def sample_submission():
    from backend.schemas.models import EvaluationSubmission
    return EvaluationSubmission(
        question="What is the capital of France?",
        ai_response="The capital of France is Paris, known as the City of Light.",
        reference_answer="Paris is the capital and most populous city of France.",
        source_document="France is a country in Western Europe. Its capital is Paris.",
    )


@pytest.fixture
def hallucinated_submission():
    from backend.schemas.models import EvaluationSubmission
    return EvaluationSubmission(
        question="What is the capital of Australia?",
        ai_response="The capital of Australia is Sydney, which is the largest city.",
        reference_answer="Canberra is the capital of Australia. Sydney is the largest city but not the capital.",
    )


@pytest.fixture
def irrelevant_submission():
    from backend.schemas.models import EvaluationSubmission
    return EvaluationSubmission(
        question="What is the boiling point of water?",
        ai_response="Python is a high-level programming language known for its simplicity.",
    )
