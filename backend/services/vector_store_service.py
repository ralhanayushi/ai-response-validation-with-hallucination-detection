"""
Vector Store Service — ChromaDB wrapper for the Reference Knowledge Base.
Handles indexing benchmark chunks and semantic retrieval.
"""
from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from backend.config import get_settings
from backend.schemas.models import EvidenceChunk
from backend.services.embedding_service import get_embedding_service

logger = logging.getLogger(__name__)
settings = get_settings()


class VectorStoreService:
    """Persistent ChromaDB-backed vector store for the knowledge base."""

    def __init__(self):
        chroma_path = str(settings.chroma_path)
        logger.info("Connecting to ChromaDB at: %s", chroma_path)
        self._client = chromadb.PersistentClient(
            path=chroma_path,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=settings.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._embedder = get_embedding_service()
        logger.info(
            "ChromaDB collection '%s' ready. Current count: %d",
            settings.chroma_collection_name,
            self._collection.count(),
        )

    # ──────────────────── Indexing ────────────────────

    def add_chunks(
        self,
        texts: list[str],
        metadatas: list[dict[str, Any]],
        ids: list[str] | None = None,
    ) -> int:
        """Embed and add chunks to the vector store. Returns count added."""
        if not texts:
            return 0

        if ids is None:
            ids = [str(uuid.uuid4()) for _ in texts]

        embeddings = self._embedder.embed_batch(texts)

        # ChromaDB add in batches of 500 to avoid memory issues
        batch_size = 500
        total_added = 0
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            batch_meta = metadatas[i : i + batch_size]
            batch_ids = ids[i : i + batch_size]
            batch_embs = embeddings[i : i + batch_size]

            self._collection.add(
                documents=batch_texts,
                embeddings=batch_embs,
                metadatas=batch_meta,
                ids=batch_ids,
            )
            total_added += len(batch_texts)
            logger.info("Indexed batch %d–%d", i, i + len(batch_texts))

        return total_added

    # ──────────────────── Retrieval ───────────────────

    def query(
        self,
        question: str,
        top_k: int | None = None,
        where: dict[str, Any] | None = None,
    ) -> list[EvidenceChunk]:
        """Retrieve top-k semantically similar chunks for a question."""
        k = top_k or settings.top_k_retrieval
        query_embedding = self._embedder.embed(question)

        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(k, max(1, self._collection.count())),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        results = self._collection.query(**kwargs)

        chunks: list[EvidenceChunk] = []
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        for doc, meta, dist in zip(docs, metas, dists):
            # ChromaDB cosine distance → similarity: sim = 1 - dist
            similarity = round(1.0 - float(dist), 4)
            chunks.append(
                EvidenceChunk(
                    chunk_id=meta.get("chunk_id", str(uuid.uuid4())),
                    text=doc,
                    dataset=meta.get("dataset", "unknown"),
                    question=meta.get("source_question"),
                    answer=meta.get("source_answer"),
                    score=similarity,
                    metadata=meta,
                )
            )

        return chunks

    # ──────────────────── Stats ───────────────────────

    def count(self) -> int:
        return self._collection.count()

    def dataset_stats(self) -> dict[str, int]:
        """Return chunk counts per dataset."""
        if self._collection.count() == 0:
            return {}
        try:
            all_meta = self._collection.get(include=["metadatas"])["metadatas"]
            counts: dict[str, int] = {}
            for m in all_meta:
                ds = m.get("dataset", "unknown")
                counts[ds] = counts.get(ds, 0) + 1
            return counts
        except Exception as exc:
            logger.warning("Could not compute dataset stats: %s", exc)
            return {}

    def delete_by_dataset(self, dataset: str) -> None:
        """Remove all chunks belonging to a specific dataset."""
        self._collection.delete(where={"dataset": dataset})
        logger.info("Deleted all chunks for dataset: %s", dataset)


_vs_instance: VectorStoreService | None = None


def get_vector_store() -> VectorStoreService:
    global _vs_instance
    if _vs_instance is None:
        _vs_instance = VectorStoreService()
    return _vs_instance
