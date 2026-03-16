"""
Frontend configuration.

Reads from .env (same file as the backend in local dev,
or injected as environment variables in Docker).
"""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# frontend/app/config.py → go up two levels to reach rag-chatbot/.env
_ENV_FILE = str(Path(__file__).resolve().parent.parent.parent / ".env")


class FrontendSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    BACKEND_URL: str = "http://localhost:8000"
    API_KEY: str = "change-me-in-dotenv"
    API_V1_PREFIX: str = "/api/v1"
    REQUEST_TIMEOUT: int = 90  # seconds — allow time for LLM inference
    UPLOAD_TIMEOUT: int = 120  # seconds — allow time for large PDF processing
