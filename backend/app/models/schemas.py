"""
Pydantic schemas for all API request/response models.

Everything the API accepts or returns is defined here so that
FastAPI can auto-generate OpenAPI docs and validate data at the boundary.
"""
import uuid
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


# ── Chat ─────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, description="User question")
    conversation_id: Optional[str] = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique conversation identifier (auto-generated if omitted)",
    )
    top_k: Optional[int] = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of document chunks to retrieve from FAISS",
    )

    model_config = {"json_schema_extra": {
        "example": {
            "question": "What is the refund policy?",
            "top_k": 5,
        }
    }}


class SourceDocument(BaseModel):
    content: str = Field(..., description="Relevant text chunk")
    source: str = Field(..., description="Source filename")
    page: Optional[int] = Field(None, description="Page number in the original PDF")
    score: Optional[float] = Field(None, description="FAISS L2 similarity score (lower = closer)")


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceDocument]
    conversation_id: str
    processing_time_ms: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ── Documents ─────────────────────────────────────────────────────────────────

class DocumentUploadResponse(BaseModel):
    filename: str
    status: str
    chunks_created: int
    message: str


class IndexStatusResponse(BaseModel):
    total_pdf_files: int
    total_chunks_indexed: int
    vector_store_ready: bool
    last_updated: Optional[datetime] = None


# ── Health ────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    version: str
    environment: str
    vector_store_ready: bool
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ── Errors ────────────────────────────────────────────────────────────────────

class ErrorResponse(BaseModel):
    error: str
    detail: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
