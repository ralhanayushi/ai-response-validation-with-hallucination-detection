"""
AI Response Validation System — Backend Configuration
Loads all settings from environment variables via pydantic-settings.
"""
from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Gemini
    gemini_api_key: str = ""
    gemini_model: str = "gemini-flash-lite-latest"

    # Embeddings
    embedding_model: str = "all-MiniLM-L6-v2"

    # ChromaDB
    chroma_persist_directory: str = "./data/chroma_db"
    chroma_collection_name: str = "ai_validator_kb"

    # SQLite
    database_url: str = "sqlite+aiosqlite:///./data/submissions/evaluations.db"

    # Retrieval
    top_k_retrieval: int = 5
    chunk_size: int = 400
    chunk_overlap: int = 80

    # Knowledge Base
    kb_datasets: str = "truthfulqa,squad"
    kb_sample_size: int = 500

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    max_upload_size_mb: int = 10

    # Scoring weights
    weight_relevance: float = 0.25
    weight_accuracy: float = 0.30
    weight_hallucination: float = 0.30
    weight_completeness: float = 0.15

    @property
    def gemini_configured(self) -> bool:
        return bool(self.gemini_api_key and self.gemini_api_key.strip())

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def chroma_path(self) -> Path:
        p = Path(self.chroma_persist_directory)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def dataset_list(self) -> list[str]:
        return [d.strip() for d in self.kb_datasets.split(",") if d.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
