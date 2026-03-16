"""
Document management endpoints.

POST /api/v1/documents/upload
  - Accepts a PDF file upload
  - Validates type and size
  - Saves to data/documents/
  - Indexes immediately into FAISS

GET /api/v1/documents/status
  - Returns current index statistics

Both endpoints require X-API-Key.
"""
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status

from app.config import get_settings
from app.core.logger import get_logger
from app.core.security import verify_api_key
from app.exceptions import DocumentProcessingError, VectorStoreError
from app.models.schemas import DocumentUploadResponse, ErrorResponse, IndexStatusResponse

router = APIRouter()
logger = get_logger(__name__)
settings = get_settings()

_ALLOWED_EXTENSIONS = {".pdf"}
_MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB


@router.post(
    "/documents/upload",
    response_model=DocumentUploadResponse,
    summary="Upload and index a PDF document",
    responses={
        400: {"model": ErrorResponse, "description": "Invalid file type"},
        403: {"model": ErrorResponse, "description": "Invalid API key"},
        413: {"model": ErrorResponse, "description": "File too large"},
        422: {"model": ErrorResponse, "description": "Processing failed"},
    },
)
async def upload_document(
    request: Request,
    file: UploadFile = File(..., description="PDF file to index"),
    _: str = Depends(verify_api_key),
) -> DocumentUploadResponse:
    # ── Validate extension ────────────────────────────────────────────────
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename is required.",
        )

    suffix = Path(file.filename).suffix.lower()
    if suffix not in _ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{suffix}'. Only PDF files are accepted.",
        )

    # ── Read and validate size ────────────────────────────────────────────
    content = await file.read()
    if len(content) > _MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds the 50 MB limit ({len(content) / 1_048_576:.1f} MB).",
        )

    # ── Sanitise filename and persist ─────────────────────────────────────
    # Use only the basename to prevent path traversal attacks
    safe_name = Path(file.filename).name
    save_path = Path(settings.DATA_DIR) / safe_name
    save_path.parent.mkdir(parents=True, exist_ok=True)

    with open(save_path, "wb") as f:
        f.write(content)

    logger.info(f"Saved uploaded file: '{safe_name}' ({len(content) / 1024:.1f} KB)")

    # ── Index ─────────────────────────────────────────────────────────────
    try:
        doc_service = request.app.state.document_service
        vs_service = request.app.state.vector_store_service

        chunks = await doc_service.index_uploaded_document(str(save_path), vs_service)

        return DocumentUploadResponse(
            filename=safe_name,
            status="success",
            chunks_created=chunks,
            message=f"'{safe_name}' indexed successfully — {chunks} chunks created.",
        )

    except DocumentProcessingError as exc:
        logger.error(f"Document processing failed for '{safe_name}': {exc}")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    except VectorStoreError as exc:
        logger.error(f"Vector store error while indexing '{safe_name}': {exc}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.get(
    "/documents/status",
    response_model=IndexStatusResponse,
    summary="Get vector store index status",
)
async def get_index_status(
    request: Request,
    _: str = Depends(verify_api_key),
) -> IndexStatusResponse:
    vs_service = request.app.state.vector_store_service
    data_dir = Path(settings.DATA_DIR)

    pdf_files = sorted(data_dir.glob("**/*.pdf")) if data_dir.exists() else []

    return IndexStatusResponse(
        total_pdf_files=len(pdf_files),
        total_chunks_indexed=vs_service.get_index_size(),
        vector_store_ready=vs_service.is_ready,
    )
