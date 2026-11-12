"""
Knowledge Base Ingestion Service (M1.4)
========================================
Loads, cleans, chunks, and indexes TruthfulQA and SQuAD benchmark datasets
from Hugging Face into ChromaDB for RAG-grounded evaluation.
"""
from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass
from typing import Any

from backend.config import get_settings
from backend.services.vector_store_service import get_vector_store

logger = logging.getLogger(__name__)
settings = get_settings()


@dataclass
class KBChunk:
    text: str
    metadata: dict[str, Any]
    chunk_id: str = ""

    def __post_init__(self):
        if not self.chunk_id:
            self.chunk_id = str(uuid.uuid4())


# ──────────────────── Text Utilities ──────────────────────────

def clean_text(text: str) -> str:
    """Remove excessive whitespace and control characters."""
    if not text:
        return ""
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    return text


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[str]:
    """
    Split text into overlapping character-based chunks.
    chunk_size and overlap are in characters (≈ words × 5).
    """
    cs = chunk_size or settings.chunk_size * 5  # chars per chunk
    ov = overlap or settings.chunk_overlap * 5

    if len(text) <= cs:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + cs, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start += cs - ov
    return chunks


# ──────────────────── Dataset Loaders ─────────────────────────

def load_truthfulqa(sample_size: int) -> list[KBChunk]:
    """Load TruthfulQA generation split and convert to KB chunks."""
    try:
        from datasets import load_dataset
        logger.info("Loading TruthfulQA from Hugging Face (sample=%d)...", sample_size)
        ds = load_dataset("truthful_qa", "generation", split="validation", trust_remote_code=False)
        ds = ds.select(range(min(sample_size, len(ds))))

        chunks: list[KBChunk] = []
        for row in ds:
            question = clean_text(row.get("question", ""))
            # Use best_answer or first correct answer
            answer = clean_text(
                row.get("best_answer")
                or (row["correct_answers"][0] if row.get("correct_answers") else "")
            )
            source = clean_text(row.get("source", ""))
            category = clean_text(row.get("category", ""))

            if not question or not answer:
                continue

            # Compose a rich text block for embedding
            text = f"Question: {question}\nAnswer: {answer}"
            if source:
                text += f"\nSource: {source}"

            # Chunk if the text is long
            for sub in chunk_text(text):
                chunks.append(
                    KBChunk(
                        text=sub,
                        metadata={
                            "dataset": "truthfulqa",
                            "source_question": question,
                            "source_answer": answer,
                            "category": category,
                            "source": source,
                        },
                    )
                )

        logger.info("TruthfulQA: %d chunks created from %d rows.", len(chunks), len(ds))
        return chunks

    except Exception as exc:
        logger.error("Failed to load TruthfulQA: %s", exc)
        return []


def load_squad(sample_size: int) -> list[KBChunk]:
    """Load SQuAD v1 validation set and convert to KB chunks."""
    try:
        from datasets import load_dataset
        logger.info("Loading SQuAD from Hugging Face (sample=%d)...", sample_size)
        ds = load_dataset("rajpurkar/squad", split="validation", trust_remote_code=False)
        ds = ds.select(range(min(sample_size, len(ds))))

        chunks: list[KBChunk] = []
        seen_contexts: set[str] = set()

        for row in ds:
            question = clean_text(row.get("question", ""))
            context = clean_text(row.get("context", ""))
            answers = row.get("answers", {})
            answer_texts = answers.get("text", [])
            answer = clean_text(answer_texts[0]) if answer_texts else ""
            title = clean_text(row.get("title", ""))

            if not question or not context:
                continue

            # Index context paragraphs (avoid duplicate contexts)
            ctx_key = context[:200]
            if ctx_key not in seen_contexts:
                seen_contexts.add(ctx_key)
                for sub in chunk_text(context):
                    chunks.append(
                        KBChunk(
                            text=sub,
                            metadata={
                                "dataset": "squad",
                                "source_question": question,
                                "source_answer": answer,
                                "title": title,
                                "chunk_type": "context",
                            },
                        )
                    )
            else:
                # Still index the QA pair
                text = f"Question: {question}\nAnswer: {answer}\nContext: {context[:300]}"
                chunks.append(
                    KBChunk(
                        text=text,
                        metadata={
                            "dataset": "squad",
                            "source_question": question,
                            "source_answer": answer,
                            "title": title,
                            "chunk_type": "qa_pair",
                        },
                    )
                )

        logger.info("SQuAD: %d chunks created from %d rows.", len(chunks), len(ds))
        return chunks

    except Exception as exc:
        logger.error("Failed to load SQuAD: %s", exc)
        return []


# ──────────────────── Main Ingestion ──────────────────────────

LOADER_MAP = {
    "truthfulqa": load_truthfulqa,
    "squad": load_squad,
}


def build_knowledge_base(
    datasets: list[str] | None = None,
    sample_size: int | None = None,
    force_reindex: bool = False,
) -> dict[str, Any]:
    """
    Build or update the reference knowledge base.
    
    Args:
        datasets: List of dataset names to load. Defaults to settings.dataset_list.
        sample_size: Max rows per dataset. Defaults to settings.kb_sample_size.
        force_reindex: If True, delete existing chunks before re-indexing.
    
    Returns:
        dict with 'total_chunks', 'dataset_counts', 'skipped'.
    """
    vs = get_vector_store()
    ds_names = datasets or settings.dataset_list
    n_samples = sample_size or settings.kb_sample_size
    result: dict[str, Any] = {"total_chunks": 0, "dataset_counts": {}, "skipped": []}

    existing_stats = vs.dataset_stats()

    for ds_name in ds_names:
        loader = LOADER_MAP.get(ds_name)
        if loader is None:
            logger.warning("Unknown dataset: %s — skipping.", ds_name)
            result["skipped"].append(ds_name)
            continue

        # Skip if already indexed (unless force)
        if not force_reindex and existing_stats.get(ds_name, 0) > 0:
            logger.info("Dataset '%s' already indexed (%d chunks). Skipping.", 
                        ds_name, existing_stats[ds_name])
            result["dataset_counts"][ds_name] = existing_stats[ds_name]
            result["total_chunks"] += existing_stats[ds_name]
            continue

        if force_reindex:
            vs.delete_by_dataset(ds_name)

        chunks = loader(n_samples)
        if not chunks:
            result["skipped"].append(ds_name)
            continue

        texts = [c.text for c in chunks]
        metas = [{"chunk_id": c.chunk_id, **c.metadata} for c in chunks]
        ids = [c.chunk_id for c in chunks]

        added = vs.add_chunks(texts, metas, ids)
        result["dataset_counts"][ds_name] = added
        result["total_chunks"] += added

    logger.info("Knowledge base build complete. Total chunks: %d", result["total_chunks"])
    return result


def get_kb_status() -> dict[str, Any]:
    """Return current KB stats without triggering a build."""
    vs = get_vector_store()
    return {
        "total_chunks": vs.count(),
        "datasets": vs.dataset_stats(),
        "embedding_model": settings.embedding_model,
        "collection_name": settings.chroma_collection_name,
    }
