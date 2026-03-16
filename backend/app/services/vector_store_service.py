"""
Vector store service — FAISS index management.

Wraps LangChain's FAISS integration with:
  - create / load / save index lifecycle
  - add_documents for incremental updates
  - similarity_search_with_score for retrieval
  - is_ready property for health checks
"""
from pathlib import Path
from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from app.config import get_settings
from app.core.logger import get_logger
from app.exceptions import VectorStoreError
from app.services.embedding_service import get_embedding_model

settings = get_settings()
logger = get_logger(__name__)


class VectorStoreService:
    def __init__(self) -> None:
        self._index: Optional[FAISS] = None
        self._index_path = Path(settings.VECTOR_STORE_PATH)
        self._index_name = settings.FAISS_INDEX_NAME
        self._embeddings = get_embedding_model()

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def create_index(self, documents: list[Document]) -> None:
        """Build a new FAISS index from a list of LangChain Documents."""
        if not documents:
            raise VectorStoreError("Cannot create an index with zero documents.")
        try:
            logger.info(f"Building FAISS index from {len(documents)} chunks …")
            self._index = FAISS.from_documents(documents, self._embeddings)
            self._save_index()
            logger.info(
                f"FAISS index built — {self._index.index.ntotal} vectors stored"
            )
        except Exception as exc:
            logger.error(f"FAISS index creation failed: {exc}")
            raise VectorStoreError(f"Index creation failed: {exc}") from exc

    def load_index(self) -> bool:
        """
        Attempt to load an existing FAISS index from disk.

        Returns True on success, False if no saved index is found.
        """
        index_file = self._index_path / f"{self._index_name}.faiss"
        if not index_file.exists():
            logger.debug("No persisted FAISS index found on disk.")
            return False
        try:
            self._index = FAISS.load_local(
                folder_path=str(self._index_path),
                embeddings=self._embeddings,
                index_name=self._index_name,
                # Required by LangChain since v0.0.354 to acknowledge
                # that you trust the serialised pickle file.
                allow_dangerous_deserialization=True,
            )
            logger.info(
                f"FAISS index loaded from '{self._index_path}' — "
                f"{self._index.index.ntotal} vectors"
            )
            return True
        except Exception as exc:
            logger.error(f"Failed to load FAISS index: {exc}")
            return False

    def add_documents(self, documents: list[Document]) -> None:
        """Add new document chunks to an already-loaded index."""
        if self._index is None:
            raise VectorStoreError("Index is not initialised. Call create_index first.")
        try:
            self._index.add_documents(documents)
            self._save_index()
            logger.info(f"Added {len(documents)} new chunks to FAISS index")
        except Exception as exc:
            logger.error(f"Failed to add documents: {exc}")
            raise VectorStoreError(f"add_documents failed: {exc}") from exc

    # ── Retrieval ─────────────────────────────────────────────────────────

    def similarity_search(
        self,
        query: str,
        k: int = 5,
    ) -> list[tuple[Document, float]]:
        """
        Return the top-k most similar chunks with their L2 distances.

        Lower distance = more similar to the query.
        """
        if self._index is None:
            raise VectorStoreError(
                "Vector store is not ready. Please upload documents first."
            )
        try:
            results = self._index.similarity_search_with_score(query, k=k)
            logger.debug(f"Retrieved {len(results)} candidates for query")
            return results
        except Exception as exc:
            logger.error(f"Similarity search failed: {exc}")
            raise VectorStoreError(f"Search failed: {exc}") from exc

    # ── Helpers ───────────────────────────────────────────────────────────

    def get_index_size(self) -> int:
        """Return the number of vectors in the index (0 if not loaded)."""
        if self._index is None:
            return 0
        return self._index.index.ntotal

    @property
    def is_ready(self) -> bool:
        return self._index is not None

    # ── Private ───────────────────────────────────────────────────────────

    def _save_index(self) -> None:
        self._index_path.mkdir(parents=True, exist_ok=True)
        self._index.save_local(
            folder_path=str(self._index_path),
            index_name=self._index_name,
        )
        logger.debug(f"FAISS index persisted to '{self._index_path}'")
