"""
Document service — PDF ingestion and text chunking.

Responsibilities:
  1. Load PDF files using LangChain's PyPDFLoader (preserves page metadata)
  2. Split text into overlapping chunks using RecursiveCharacterTextSplitter
  3. Orchestrate the full index-on-startup or index-after-upload workflow
"""
from pathlib import Path
from typing import Optional

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings
from app.core.logger import get_logger
from app.exceptions import DocumentProcessingError

settings = get_settings()
logger = get_logger(__name__)


class DocumentService:
    def __init__(self) -> None:
        self.data_dir = Path(settings.DATA_DIR)
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            length_function=len,
            # Try larger logical separators first, fall back to character level
            separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
        )

    # ── Public API ────────────────────────────────────────────────────────

    def load_pdf(self, file_path: str) -> list[Document]:
        """Load a single PDF and return a list of page-level Documents."""
        try:
            loader = PyPDFLoader(file_path)
            docs = loader.load()
            logger.info(f"Loaded {len(docs)} page(s) from '{Path(file_path).name}'")
            return docs
        except Exception as exc:
            logger.error(f"Failed to load '{file_path}': {exc}")
            raise DocumentProcessingError(f"Could not load PDF '{file_path}': {exc}") from exc

    def load_all_documents(self) -> list[Document]:
        """Discover and load every PDF under DATA_DIR recursively."""
        if not self.data_dir.exists():
            logger.warning(f"Data directory not found: {self.data_dir}. Creating it.")
            self.data_dir.mkdir(parents=True, exist_ok=True)
            return []

        pdf_files = sorted(self.data_dir.glob("**/*.pdf"))
        if not pdf_files:
            logger.warning(f"No PDF files found in '{self.data_dir}'")
            return []

        all_docs: list[Document] = []
        for pdf_path in pdf_files:
            try:
                all_docs.extend(self.load_pdf(str(pdf_path)))
            except DocumentProcessingError as exc:
                # Log and skip broken PDFs rather than aborting the whole batch
                logger.error(f"Skipping '{pdf_path.name}': {exc}")

        logger.info(
            f"Loaded {len(all_docs)} page(s) from {len(pdf_files)} PDF file(s)"
        )
        return all_docs

    def split_documents(self, documents: list[Document]) -> list[Document]:
        """Split page-level documents into smaller, overlapping chunks."""
        if not documents:
            return []
        chunks = self._splitter.split_documents(documents)
        logger.info(
            f"Split {len(documents)} page(s) → {len(chunks)} chunks "
            f"(size={settings.CHUNK_SIZE}, overlap={settings.CHUNK_OVERLAP})"
        )
        return chunks

    async def index_documents(self, vector_store_service) -> int:
        """
        Full pipeline called at startup.

        1. Try to restore an existing FAISS index from disk.
        2. If none exists, load + split + index all PDFs.
        Returns the number of indexed chunks.
        """
        logger.info("Initialising document index …")

        if vector_store_service.load_index():
            count = vector_store_service.get_index_size()
            logger.info(f"Restored existing FAISS index ({count} vectors)")
            return count

        documents = self.load_all_documents()
        if not documents:
            return 0

        chunks = self.split_documents(documents)
        vector_store_service.create_index(chunks)
        return len(chunks)

    async def index_uploaded_document(
        self,
        file_path: str,
        vector_store_service,
    ) -> int:
        """
        Index a single newly-uploaded PDF.

        Adds to an existing index if one is loaded; creates a new one otherwise.
        """
        docs = self.load_pdf(file_path)
        chunks = self.split_documents(docs)

        if vector_store_service.is_ready:
            vector_store_service.add_documents(chunks)
        else:
            vector_store_service.create_index(chunks)

        logger.info(
            f"Indexed upload '{Path(file_path).name}' → {len(chunks)} new chunks"
        )
        return len(chunks)
