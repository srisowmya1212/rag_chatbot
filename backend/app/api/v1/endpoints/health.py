"""
Health check endpoint.

Returns application status, version, environment, and whether
the vector store has been initialised. Useful for Docker healthchecks
and external monitoring.
"""
from fastapi import APIRouter, Request

from app.config import get_settings
from app.models.schemas import HealthResponse

router = APIRouter()
settings = get_settings()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Application health check",
    description="Returns service health status. No API key required.",
)
async def health_check(request: Request) -> HealthResponse:
    vector_store_ready = False
    if hasattr(request.app.state, "vector_store_service"):
        vector_store_ready = request.app.state.vector_store_service.is_ready

    return HealthResponse(
        status="healthy",
        version=settings.APP_VERSION,
        environment=settings.ENVIRONMENT,
        vector_store_ready=vector_store_ready,
    )
