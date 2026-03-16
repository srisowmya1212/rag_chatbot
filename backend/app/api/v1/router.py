"""
V1 API Router — aggregates all endpoint routers.
"""
from fastapi import APIRouter

from app.api.v1.endpoints import chat, documents, health

api_router = APIRouter()

api_router.include_router(health.router, tags=["Health"])
api_router.include_router(chat.router, tags=["Chat"])
api_router.include_router(documents.router, tags=["Documents"])
