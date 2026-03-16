"""
RAG Pipeline — the main orchestrator.

Flow per query:
  1. DocumentRetriever fetches top-k chunks from FAISS
  2. AnswerGenerator formats context + runs async DeepSeek call
  3. Returns ChatResponse with answer, sources, and timing metadata
"""
import time

from langchain_core.documents import Document

from app.core.logger import get_logger
from app.models.schemas import ChatResponse, SourceDocument
from app.rag.generator import AnswerGenerator
from app.rag.retriever import DocumentRetriever
from app.services.vector_store_service import VectorStoreService

logger = get_logger(__name__)


class RAGPipeline:
    def __init__(self, vector_store_service: VectorStoreService) -> None:
        self._retriever = DocumentRetriever(vector_store_service)
        self._generator = AnswerGenerator()

    async def query(
        self,
        question: str,
        conversation_id: str,
        top_k: int = 5,
    ) -> ChatResponse:
        """
        Execute the full Retrieve → Generate pipeline.

        Args:
            question:        The user's natural-language question.
            conversation_id: Identifier for the ongoing conversation.
            top_k:           Number of FAISS chunks to retrieve.

        Returns:
            ChatResponse with the generated answer and source metadata.
        """
        t_start = time.perf_counter()
        logger.info(f"RAG query [{conversation_id[:8]}]: {question[:100]!r}")

        # ── Step 1: Retrieve ──────────────────────────────────────────────
        results: list[tuple[Document, float]] = self._retriever.retrieve(
            question, k=top_k
        )

        documents = [doc for doc, _ in results]

        sources = [
            SourceDocument(
                content=doc.page_content[:500],
                source=doc.metadata.get("source", "Unknown"),
                page=doc.metadata.get("page"),
                score=round(float(score), 4),
            )
            for doc, score in results
        ]

        # ── Step 2: Generate ──────────────────────────────────────────────
        answer = await self._generator.generate(question, documents)

        elapsed_ms = (time.perf_counter() - t_start) * 1000
        logger.info(
            f"RAG pipeline completed in {elapsed_ms:.1f}ms — "
            f"{len(sources)} source(s) cited"
        )

        return ChatResponse(
            answer=answer,
            sources=sources,
            conversation_id=conversation_id,
            processing_time_ms=round(elapsed_ms, 2),
        )
