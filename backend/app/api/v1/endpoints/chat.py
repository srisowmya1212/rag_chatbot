"""
Chat endpoint.

POST /api/v1/chat
  - Validates the question
  - Checks that the vector store is ready
  - Runs the RAG pipeline (retrieve + generate)
  - Returns the answer with cited sources

Protected by X-API-Key header.
"""
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.core.logger import get_logger
from app.core.security import verify_api_key
from app.exceptions import LLMError, RAGPipelineError, VectorStoreError
from app.models.schemas import ChatRequest, ChatResponse, ErrorResponse
from app.rag.pipeline import RAGPipeline

router = APIRouter()
logger = get_logger(__name__)


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Ask a question about your documents",
    responses={
        403: {"model": ErrorResponse, "description": "Invalid API key"},
        503: {"model": ErrorResponse, "description": "Vector store not ready"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
)
async def chat(
    request: Request,
    body: ChatRequest,
    _: str = Depends(verify_api_key),
) -> ChatResponse:
    """
    RAG-powered Q&A endpoint.

    1. Retrieve semantically similar chunks from the FAISS vector store.
    2. Inject them as context into a DeepSeek prompt.
    3. Return the generated answer with source citations.
    """
    vector_store_service = request.app.state.vector_store_service

    if not vector_store_service.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "The vector store is not ready. "
                "Upload PDF documents via POST /api/v1/documents/upload first."
            ),
        )

    conversation_id = body.conversation_id or str(uuid.uuid4())

    try:
        pipeline = RAGPipeline(vector_store_service)
        response = await pipeline.query(
            question=body.question,
            conversation_id=conversation_id,
            top_k=body.top_k or 5,
        )
        return response

    except VectorStoreError as exc:
        logger.error(f"Vector store error during chat: {exc}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    except LLMError as exc:
        logger.error(f"LLM error during chat: {exc}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"LLM service error: {exc}",
        ) from exc

    except (RAGPipelineError, Exception) as exc:
        logger.error(f"Unexpected error in /chat: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while processing your request.",
        ) from exc
