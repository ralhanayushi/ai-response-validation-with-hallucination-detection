"""
AI Response Validation System — FastAPI Application Entry Point
"""
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.api.routes import router
from backend.config import get_settings
from backend.database.db import init_db

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    logger.info("=" * 60)
    logger.info("AI Response Validation System — Starting Up")
    logger.info("Gemini configured: %s", settings.gemini_configured)
    logger.info("Model: %s", settings.gemini_model)

    # Initialize database
    await init_db()
    logger.info("Database initialised.")

    yield

    logger.info("AI Response Validation System — Shutting Down")


app = FastAPI(
    title="AI Response Validation System",
    description=(
        "An intelligent multi-agent platform for evaluating AI-generated responses "
        "across relevance, accuracy, hallucination, and completeness dimensions. "
        "Milestone 1 — Foundation & Evaluation Understanding."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/", tags=["Root"])
async def root():
    return {
        "service": "AI Response Validation System",
        "version": "1.0.0",
        "milestone": "M1 — Foundation & Evaluation Understanding",
        "docs": "/docs",
        "health": "/api/v1/health",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
        reload_dirs=["backend"],
        log_level="info",
    )
