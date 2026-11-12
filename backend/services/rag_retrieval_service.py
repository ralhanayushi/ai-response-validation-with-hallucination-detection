"""
RAG Retrieval Service
=====================
Retrieves relevant evidence from the knowledge base for a given question.
Combines semantic retrieval from ChromaDB with optional keyword boosting.
"""
from __future__ import annotations

import logging
from typing import Any

from backend.config import get_settings
from backend.schemas.models import EvidenceChunk
from backend.services.vector_store_service import get_vector_store

logger = logging.getLogger(__name__)
settings = get_settings()


class RAGRetrievalService:
    """Retrieves grounding evidence from the reference knowledge base."""

    def __init__(self):
        self._vs = get_vector_store()

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        dataset_filter: str | None = None,
        min_score: float = 0.20,
    ) -> list[EvidenceChunk]:
        """
        Retrieve top-k evidence chunks for a question.

        Args:
            question: The user question to search against.
            top_k: Number of results to retrieve.
            dataset_filter: Restrict to a specific dataset ('truthfulqa'|'squad').
            min_score: Minimum cosine similarity to include.

        Returns:
            Ordered list of EvidenceChunk objects (best match first).
        """
        k = top_k or settings.top_k_retrieval
        where = {"dataset": dataset_filter} if dataset_filter else None

        if self._vs.count() == 0:
            logger.warning("Knowledge base is empty. No evidence can be retrieved.")
            return []

        chunks = self._vs.query(question=question, top_k=k, where=where)

        # Filter by minimum similarity
        filtered = [c for c in chunks if c.score >= min_score]
        logger.info(
            "Retrieved %d chunks (before filter: %d) for question: %.80s",
            len(filtered), len(chunks), question,
        )
        return filtered

    def retrieve_for_evaluation(
        self,
        question: str,
        ai_response: str,
        top_k: int | None = None,
    ) -> list[EvidenceChunk]:
        """
        Enhanced retrieval combining question + response context.
        Runs two passes and merges via score-based deduplication.
        """
        k = top_k or settings.top_k_retrieval

        q_results = self.retrieve(question, top_k=k)
        # Second pass: search using key terms from both question and response
        combined_query = f"{question[:200]} {ai_response[:200]}"
        qr_results = self.retrieve(combined_query, top_k=k)

        # Merge and deduplicate by chunk_id, keeping highest score
        seen: dict[str, EvidenceChunk] = {}
        for chunk in q_results + qr_results:
            if chunk.chunk_id not in seen or chunk.score > seen[chunk.chunk_id].score:
                seen[chunk.chunk_id] = chunk

        merged = sorted(seen.values(), key=lambda c: c.score, reverse=True)[:k]
        return merged


_rag_service: RAGRetrievalService | None = None


def get_rag_service() -> RAGRetrievalService:
    global _rag_service
    if _rag_service is None:
        _rag_service = RAGRetrievalService()
    return _rag_service
