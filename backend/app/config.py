"""
Application configuration.

All settings are loaded from environment variables (or .env file).
Uses pydantic-settings for type-safe, validated configuration.
"""
from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Absolute path to the backend/ directory
BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR.parent / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Application ──────────────────────────────────────────────────────────
    APP_NAME: str = "RAG Chatbot"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    ENVIRONMENT: str = "production"

    # ── API ───────────────────────────────────────────────────────────────────
    API_V1_PREFIX: str = "/api/v1"
    BACKEND_CORS_ORIGINS: list[str] = [
        "http://localhost:8501",
        "http://frontend:8501",
    ]

    # ── Security ──────────────────────────────────────────────────────────────
    API_KEY: str = "change-me-in-dotenv"

    # ── DeepSeek LLM ──────────────────────────────────────────────────────────
    DEEPSEEK_API_KEY: str = ""
    DEEPSEEK_BASE_URL: str = "https://api.deepseek.com"
    DEEPSEEK_MODEL: str = "deepseek-chat"
    DEEPSEEK_MAX_TOKENS: int = 1024
    DEEPSEEK_TEMPERATURE: float = 0.1

    # ── Embeddings (sentence-transformers — free, local) ──────────────────────
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_DEVICE: str = "cpu"

    # ── FAISS Vector Store ────────────────────────────────────────────────────
    VECTOR_STORE_PATH: str = str(BASE_DIR / "vector_store")
    FAISS_INDEX_NAME: str = "documents"

    # ── Document Processing ───────────────────────────────────────────────────
    DATA_DIR: str = str(BASE_DIR / "data" / "documents")
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200

    # ── RAG Retrieval ─────────────────────────────────────────────────────────
    TOP_K_RETRIEVAL: int = 5
    # FAISS returns L2 distance — lower = more similar.
    # 1.5 is a good starting threshold for normalized embeddings.
    SIMILARITY_THRESHOLD: float = 1.5

    # ── Logging ───────────────────────────────────────────────────────────────
    LOG_LEVEL: str = "INFO"
    LOG_DIR: str = str(BASE_DIR / "logs")

    # ── Server ────────────────────────────────────────────────────────────────
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    WORKERS: int = 1

    @field_validator("LOG_LEVEL")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if v.upper() not in allowed:
            raise ValueError(f"LOG_LEVEL must be one of {allowed}")
        return v.upper()


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings singleton."""
    return Settings()
