"""
FastAPI application factory.

lifespan() handles startup (load embedding model, build/restore FAISS index)
and shutdown cleanup. Services are stored on app.state so endpoints can
access them without global singletons.
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.core.logger import get_logger, setup_logging
from app.middleware import RequestLoggingMiddleware
from app.api.v1.router import api_router
from app.services.document_service import DocumentService
from app.services.vector_store_service import VectorStoreService

settings = get_settings()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Startup ───────────────────────────────────────────────────────────
    setup_logging()
    logger.info(
        f"Starting {settings.APP_NAME} v{settings.APP_VERSION} "
        f"[{settings.ENVIRONMENT}]"
    )

    vector_store_service = VectorStoreService()
    document_service = DocumentService()

    try:
        chunk_count = await document_service.index_documents(vector_store_service)
        if chunk_count:
            logger.info(f"Vector store ready — {chunk_count} chunks indexed")
        else:
            logger.warning(
                "Vector store is empty. Upload PDFs via POST /api/v1/documents/upload "
                "or place files in backend/data/documents/ and restart."
            )
    except Exception as exc:
        # Don't crash startup — app can still serve /health and accept uploads
        logger.error(f"Could not build vector store on startup: {exc}")

    app.state.vector_store_service = vector_store_service
    app.state.document_service = document_service

    logger.info("Startup complete — application is ready")
    yield

    # ── Shutdown ──────────────────────────────────────────────────────────
    logger.info("Shutting down application")


def create_application() -> FastAPI:
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="Production-grade RAG Chatbot API powered by FAISS + DeepSeek",
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )

    # CORS — restrict to known origins in production
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.BACKEND_CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    # Request logging (runs after CORS)
    app.add_middleware(RequestLoggingMiddleware)

    # API routes
    app.include_router(api_router, prefix=settings.API_V1_PREFIX)

    return app


app = create_application()
