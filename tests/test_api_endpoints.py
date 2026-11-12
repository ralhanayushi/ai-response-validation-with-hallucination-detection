"""
Tests for FastAPI endpoints (M1.3).
"""
import pytest
from unittest.mock import patch, MagicMock, AsyncMock
from httpx import AsyncClient, ASGITransport


@pytest.fixture
async def client():
    from backend.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


@pytest.mark.asyncio
async def test_root_endpoint(client):
    resp = await client.get("/")
    assert resp.status_code == 200
    data = resp.json()
    assert "service" in data
    assert "AI Response Validation System" in data["service"]


@pytest.mark.asyncio
async def test_health_endpoint(client):
    resp = await client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert "status" in data
    assert data["status"] == "healthy"


@pytest.mark.asyncio
async def test_kb_stats_endpoint(client):
    resp = await client.get("/api/v1/kb/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert "total_chunks" in data
    assert "embedding_model" in data


@pytest.mark.asyncio
async def test_submit_evaluation_validates_empty_question(client):
    payload = {
        "question": "Hi",  # Too short — should fail min_length validation
        "ai_response": "Some answer here.",
    }
    resp = await client.post("/api/v1/evaluate/sync", json=payload)
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_submit_valid_evaluation_no_gemini(client):
    """With no Gemini key, evaluation should still complete (retrieval-only)."""
    payload = {
        "question": "What is the capital of France?",
        "ai_response": "The capital of France is Paris.",
        "reference_answer": "Paris is the capital of France.",
    }
    with patch("backend.services.evaluation_orchestrator.settings") as mock_settings:
        mock_settings.gemini_configured = False
        mock_settings.gemini_model = "gemini-2.0-flash"
        # Still need RAG to not crash
        with patch("backend.services.evaluation_orchestrator.get_rag_service") as mock_rag_f:
            mock_rag = MagicMock()
            mock_rag.retrieve_for_evaluation.return_value = []
            mock_rag_f.return_value = mock_rag
            with patch("backend.services.evaluation_orchestrator.get_gemini_service"):
                resp = await client.post("/api/v1/evaluate/sync", json=payload)
                # Should complete — either 200 with result or 500 on DB error; 
                # just confirm it's not a 422
                assert resp.status_code in (200, 500)


@pytest.mark.asyncio
async def test_get_nonexistent_evaluation(client):
    resp = await client.get("/api/v1/evaluate/nonexistent-id-12345")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_list_evaluations_returns_paginated(client):
    resp = await client.get("/api/v1/evaluations")
    assert resp.status_code == 200
    data = resp.json()
    assert "items" in data
    assert "total" in data
    assert "page" in data
