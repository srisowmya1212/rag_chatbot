"""
Embedding service — sentence-transformers (free & local).

`all-MiniLM-L6-v2` produces 384-dimensional embeddings.
It is fast, accurate, and runs entirely on CPU — no API key required.

The model is downloaded from HuggingFace on first use and cached locally.
`@lru_cache` ensures only one model instance exists for the process lifetime.
"""
from functools import lru_cache

from langchain_community.embeddings import HuggingFaceEmbeddings

from app.config import get_settings
from app.core.logger import get_logger

settings = get_settings()
logger = get_logger(__name__)


@lru_cache(maxsize=1)
def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Return the singleton HuggingFaceEmbeddings instance.

    Downloads the model on first call; subsequent calls are instant.
    """
    logger.info(
        f"Loading embedding model '{settings.EMBEDDING_MODEL}' "
        f"on device='{settings.EMBEDDING_DEVICE}' …"
    )
    embeddings = HuggingFaceEmbeddings(
        model_name=settings.EMBEDDING_MODEL,
        model_kwargs={"device": settings.EMBEDDING_DEVICE},
        encode_kwargs={
            "normalize_embeddings": True,  # cosine similarity via dot product
            "batch_size": 32,
        },
    )
    logger.info("Embedding model loaded successfully")
    return embeddings
