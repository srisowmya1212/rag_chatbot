"""
Shared pytest fixtures.

Sets required environment variables before any app code imports so that
pydantic-settings validation passes without a real .env file.
"""
import os

import pytest
from fastapi.testclient import TestClient


# ── Environment setup (must happen before importing app) ─────────────────────

@pytest.fixture(autouse=True, scope="session")
def set_test_env():
    os.environ.setdefault("DEEPSEEK_API_KEY", "sk-test-key")
    os.environ.setdefault("API_KEY", "test-secret-key")
    os.environ.setdefault("ENVIRONMENT", "test")
    os.environ.setdefault("LOG_LEVEL", "DEBUG")


# ── App client ────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def client(set_test_env):
    """Provide a TestClient that skips the real lifespan (no model loading)."""
    from unittest.mock import MagicMock

    from app.main import create_application
    from app.services.vector_store_service import VectorStoreService

    app = create_application()

    # Inject a mock vector store so we don't need real embeddings in tests
    mock_vs = MagicMock(spec=VectorStoreService)
    mock_vs.is_ready = True
    mock_vs.get_index_size.return_value = 42

    # Bypass lifespan
    app.state.vector_store_service = mock_vs
    app.state.document_service = MagicMock()

    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture
def api_headers():
    return {"X-API-Key": "test-secret-key"}
