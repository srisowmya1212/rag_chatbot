"""
Tests for the /health endpoint.
"""


def test_health_returns_200(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200


def test_health_response_schema(client):
    data = client.get("/api/v1/health").json()
    assert data["status"] == "healthy"
    assert "version" in data
    assert "environment" in data
    assert isinstance(data["vector_store_ready"], bool)


def test_health_no_api_key_required(client):
    """Health check must NOT require authentication."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
