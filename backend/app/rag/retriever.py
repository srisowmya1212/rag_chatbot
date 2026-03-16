"""
Document Retriever.

Wraps the VectorStoreService and applies the similarity threshold filter.
If nothing passes the threshold, all results are returned to avoid
empty-context answers.
"""
from langchain_core.documents import Document

from app.config import get_settings
from app.core.logger import get_logger
from app.services.vector_store_service import VectorStoreService

settings = get_settings()
logger = get_logger(__name__)


class DocumentRetriever:
    def __init__(self, vector_store_service: VectorStoreService) -> None:
        self._vs = vector_store_service

    def retrieve(
        self,
        query: str,
        k: int | None = None,
    ) -> list[tuple[Document, float]]:
        """
        Retrieve the most relevant document chunks for a query.

        Args:
            query: User's natural-language question.
            k: Number of chunks to return (defaults to TOP_K_RETRIEVAL).

        Returns:
            List of (Document, score) tuples, sorted by relevance (ascending L2).
        """
        k = k or settings.TOP_K_RETRIEVAL
        logger.debug(f"Retrieving top-{k} chunks for: {query[:80]!r} …")

        results = self._vs.similarity_search(query, k=k)

        # Filter by L2 distance threshold (lower is better)
        filtered = [
            (doc, score)
            for doc, score in results
            if score <= settings.SIMILARITY_THRESHOLD
        ]

        if not filtered:
            # Threshold may be too strict — fall back to all results
            logger.debug(
                f"No results under threshold {settings.SIMILARITY_THRESHOLD}; "
                "returning all retrieved chunks"
            )
            filtered = results

        logger.info(f"Retriever returning {len(filtered)} chunk(s)")
        return filtered
