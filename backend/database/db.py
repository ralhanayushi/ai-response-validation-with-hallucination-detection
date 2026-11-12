"""
SQLAlchemy async database setup.
Stores evaluation submissions and results persistently.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from sqlalchemy import Column, DateTime, Float, Integer, String, Text, func
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from backend.config import get_settings

settings = get_settings()

# Ensure directory exists
Path("./data/submissions").mkdir(parents=True, exist_ok=True)

engine = create_async_engine(settings.database_url, echo=False)
AsyncSessionLocal = async_sessionmaker(engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class EvaluationRecord(Base):
    """Persistent storage for every evaluation submission and its result."""
    __tablename__ = "evaluations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    evaluation_id = Column(String(64), unique=True, nullable=False, index=True)
    status = Column(String(20), nullable=False, default="pending")
    question = Column(Text, nullable=False)
    ai_response = Column(Text, nullable=False)
    reference_answer = Column(Text, nullable=True)
    has_source_document = Column(Integer, default=0)  # bool as int

    # Scores (nullable until evaluation completes)
    relevance_score = Column(Float, nullable=True)
    accuracy_score = Column(Float, nullable=True)
    hallucination_score = Column(Float, nullable=True)
    completeness_score = Column(Float, nullable=True)
    overall_score = Column(Float, nullable=True)

    verdict = Column(String(40), nullable=True)
    hallucination_level = Column(String(20), nullable=True)
    summary = Column(Text, nullable=True)

    # Full JSON blob of EvaluationResult
    result_json = Column(Text, nullable=True)

    error = Column(Text, nullable=True)
    model_used = Column(String(80), nullable=True)

    submitted_at = Column(DateTime, default=func.now())
    completed_at = Column(DateTime, nullable=True)


async def init_db() -> None:
    """Create all tables if they don't exist."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def get_db() -> AsyncSession:
    """Dependency yielding a DB session."""
    async with AsyncSessionLocal() as session:
        yield session
