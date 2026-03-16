#!/usr/bin/env python3
"""
Standalone document ingestion script.

Use this to manually re-index all PDFs in data/documents/ without
starting the full FastAPI server. Useful for:
  - Initial bulk loading
  - Forcing a full re-index after document changes
  - CI/CD pipelines

Usage:
    cd backend
    python scripts/ingest.py [--force]

Options:
    --force   Rebuild the index even if one already exists on disk.
"""
import argparse
import asyncio
import sys
from pathlib import Path

# Ensure the backend/ directory is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.core.logger import get_logger, setup_logging  # noqa: E402
from app.services.document_service import DocumentService  # noqa: E402
from app.services.vector_store_service import VectorStoreService  # noqa: E402

settings = get_settings()
logger = get_logger(__name__)


async def run(force_reindex: bool = False) -> None:
    setup_logging()

    logger.info("=" * 60)
    logger.info("RAG Chatbot — Document Ingestion Script")
    logger.info(f"Data directory  : {settings.DATA_DIR}")
    logger.info(f"Vector store    : {settings.VECTOR_STORE_PATH}")
    logger.info(f"Embedding model : {settings.EMBEDDING_MODEL}")
    logger.info(f"Chunk size      : {settings.CHUNK_SIZE} / overlap {settings.CHUNK_OVERLAP}")
    logger.info("=" * 60)

    vs_service = VectorStoreService()
    doc_service = DocumentService()

    # Check for existing index
    if not force_reindex and vs_service.load_index():
        count = vs_service.get_index_size()
        logger.info(
            f"Existing index found with {count} vectors. "
            "Use --force to rebuild. Exiting."
        )
        return

    # Load documents
    documents = doc_service.load_all_documents()
    if not documents:
        logger.warning(
            f"No PDF files found in '{settings.DATA_DIR}'. "
            "Add PDF files and run this script again."
        )
        return

    # Split into chunks
    chunks = doc_service.split_documents(documents)

    # Create FAISS index
    vs_service.create_index(chunks)

    logger.info("")
    logger.info("✓ Ingestion complete!")
    logger.info(f"  Documents loaded : {len(documents)} page(s)")
    logger.info(f"  Chunks indexed   : {len(chunks)}")
    logger.info(f"  Vectors stored   : {vs_service.get_index_size()}")
    logger.info(f"  Index location   : {settings.VECTOR_STORE_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Index PDF documents into FAISS")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force rebuild even if an index already exists",
    )
    args = parser.parse_args()
    asyncio.run(run(force_reindex=args.force))


if __name__ == "__main__":
    main()
