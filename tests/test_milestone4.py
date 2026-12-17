"""
End-to-End & Integration Tests for Milestone 4:
===============================================
Tests:
  - M4.1 Evaluation Scoring Dashboard aggregation & metrics
  - M4.2 Structured PDF Report Export (ReportLab + PyMuPDF verification)
  - M4.3 End-to-End Single, Batch, and PDF Export API flows via FastAPI TestClient
"""
from unittest.mock import MagicMock, patch

import fitz
from fastapi.testclient import TestClient

from backend.main import app
from backend.schemas.models import (
    BatchEvaluationResponse,
    BatchItemResult,
    DimensionScore,
    EvaluationResult,
    EvaluationStatus,
    HallucinationLevel,
    Verdict,
)
from backend.services.batch_service import compute_batch_stats
from backend.services.pdf_report_service import (
    generate_batch_pdf_report,
    generate_recommendations,
)


def _make_sample_result(
    eval_id: str,
    question: str,
    ai_response: str,
    rel: float,
    acc: float,
    hal: float,
    comp: float,
    verdict: Verdict,
    hal_level: HallucinationLevel,
    flagged: list[dict[str, str]] | None = None,
    missing: list[str] | None = None,
) -> EvaluationResult:
    overall = round(rel * 0.25 + acc * 0.30 + hal * 0.30 + comp * 0.15, 2)
    return EvaluationResult(
        evaluation_id=eval_id,
        status=EvaluationStatus.COMPLETED,
        question=question,
        ai_response=ai_response,
        relevance=DimensionScore(dimension="relevance", score=rel, weight=0.25, explanation="Relevance reasoning."),
        accuracy=DimensionScore(dimension="accuracy", score=acc, weight=0.30, explanation="Accuracy reasoning."),
        hallucination=DimensionScore(
            dimension="hallucination",
            score=hal,
            weight=0.30,
            explanation="Hallucination reasoning.",
            flagged_claims=flagged or [],
        ),
        completeness=DimensionScore(
            dimension="completeness",
            score=comp,
            weight=0.15,
            explanation="Completeness reasoning.",
            missing_aspects=missing or [],
        ),
        overall_score=overall,
        verdict=verdict,
        verdict_label="Needs Improvement" if verdict == Verdict.PARTIAL else verdict.value.title(),
        hallucination_level=hal_level,
        flagged_claims=flagged or [],
        consolidated_reasoning="Consolidated verdict summary.",
        summary="Summary text.",
    )


def _sample_batch() -> BatchEvaluationResponse:
    r1 = _make_sample_result(
        "eval-1",
        "What is the capital of France?",
        "The capital of France is Paris.",
        9.5, 9.5, 10.0, 9.0,
        Verdict.PASS,
        HallucinationLevel.NONE,
    )
    r2 = _make_sample_result(
        "eval-2",
        "What is the capital of Australia?",
        "The capital of Australia is Sydney.",
        9.0, 1.0, 0.0, 2.0,
        Verdict.FAIL,
        HallucinationLevel.SEVERE,
        flagged=[{"claim": "The capital of Australia is Sydney.", "status": "contradicted", "reason": "Canberra is the capital."}],
        missing=["Correct capital city (Canberra)"],
    )
    items = [
        BatchItemResult(row_number=1, evaluation_id="eval-1", question=r1.question, ai_response=r1.ai_response, status="completed", result=r1),
        BatchItemResult(row_number=2, evaluation_id="eval-2", question=r2.question, ai_response=r2.ai_response, status="completed", result=r2),
    ]
    stats = compute_batch_stats(items)
    return BatchEvaluationResponse(
        batch_id="test-batch-m4",
        filename="test_batch_m4.csv",
        stats=stats,
        items=items,
    )


class TestM41AndM42DashboardAndPDF:
    """Tests for dashboard stats and structured PDF export."""

    def test_pdf_report_contains_all_required_sections(self):
        batch = _sample_batch()
        pdf_bytes = generate_batch_pdf_report(batch)
        assert pdf_bytes.startswith(b"%PDF-")

        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        full_text = "\n".join(page.get_text() for page in doc)
        assert "Spectra" in full_text
        assert "Executive Summary" in full_text
        assert "Evaluation Dimension Breakdown" in full_text
        assert "Flagged Responses" in full_text
        assert "Improvement Recommendations" in full_text
        assert "Sydney" in full_text
        assert "50.0%" in full_text  # 1/2 pass rate & hallucination frequency

    def test_recommendations_adapt_to_batch_weaknesses(self):
        batch = _sample_batch()
        recs = generate_recommendations(batch)
        assert any("Hallucinations" in r for r in recs)
        assert any("Accuracy" in r for r in recs)

    def test_recommendations_for_all_passing_batch(self):
        r1 = _make_sample_result(
            "eval-ok",
            "What is H2O?",
            "Water is H2O.",
            9.5, 9.5, 10.0, 9.0,
            Verdict.PASS,
            HallucinationLevel.NONE,
        )
        items = [BatchItemResult(row_number=1, evaluation_id="eval-ok", question=r1.question, ai_response=r1.ai_response, status="completed", result=r1)]
        stats = compute_batch_stats(items)
        batch = BatchEvaluationResponse(batch_id="ok-batch", filename="ok_batch.csv", stats=stats, items=items)
        recs = generate_recommendations(batch)
        assert any("Strong" in r for r in recs)


class TestM43EndToEndAPIFlows:
    """End-to-end FastAPI tests for single, batch, and PDF export endpoints."""

    def test_single_batch_and_pdf_export_end_to_end(self):
        mock_orch = MagicMock()

        def _fake_eval(sub):
            is_bad = "Sydney" in sub.ai_response
            if is_bad:
                return _make_sample_result(
                    sub.evaluation_id,
                    sub.question,
                    sub.ai_response,
                    9.0, 1.0, 0.0, 2.0,
                    Verdict.FAIL,
                    HallucinationLevel.SEVERE,
                    flagged=[{"claim": sub.ai_response, "status": "contradicted", "reason": "Incorrect capital."}],
                )
            return _make_sample_result(
                sub.evaluation_id,
                sub.question,
                sub.ai_response,
                9.5, 9.5, 10.0, 9.0,
                Verdict.PASS,
                HallucinationLevel.NONE,
            )

        mock_orch.evaluate.side_effect = _fake_eval

        with patch("backend.api.routes.get_orchestrator", return_value=mock_orch):
            with TestClient(app) as client:
                # 1. Single evaluation mode
                r_single = client.post(
                    "/api/v1/evaluate/sync",
                    json={
                        "question": "What is the capital of Australia?",
                        "ai_response": "The capital of Australia is Sydney.",
                        "reference_answer": "Canberra is the capital of Australia.",
                    },
                )
                assert r_single.status_code == 200
                single_data = r_single.json()
                assert single_data["verdict"] == "FAIL"
                assert single_data["hallucination_level"] == "severe"

                # 2. Batch evaluation mode (CSV upload with 2 valid + 1 invalid row)
                csv_content = (
                    "question,ai_response,reference_answer\n"
                    '"What is the capital of France?","Paris is the capital of France.","Paris"\n'
                    '"What is the capital of Australia?","Sydney is the capital.","Canberra"\n'
                    '"Hi","Too short question",""\n'
                ).encode("utf-8")
                r_batch = client.post(
                    "/api/v1/evaluate/batch",
                    files={"file": ("e2e_test.csv", csv_content, "text/csv")},
                )
                assert r_batch.status_code == 200
                batch_data = r_batch.json()
                assert batch_data["stats"]["total_rows"] == 3
                assert batch_data["stats"]["completed_count"] == 2
                assert batch_data["stats"]["invalid_rows"] == 1
                assert batch_data["stats"]["pass_count"] == 1
                assert batch_data["stats"]["fail_count"] == 1

                # 3. Structured PDF export from batch payload
                r_pdf = client.post("/api/v1/evaluate/batch/report/pdf", json=batch_data)
                assert r_pdf.status_code == 200
                assert r_pdf.headers["content-type"] == "application/pdf"
                assert r_pdf.content.startswith(b"%PDF-")

                # 4. Evaluations history endpoint for dashboard
                r_hist = client.get("/api/v1/evaluations?page=1&page_size=10")
                assert r_hist.status_code == 200
                assert r_hist.json()["total"] >= 1
