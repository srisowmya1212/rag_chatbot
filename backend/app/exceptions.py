"""
Custom domain exceptions.

Using a typed exception hierarchy lets callers catch at the right level
of specificity and map to the correct HTTP status codes in endpoints.
"""


class RAGChatbotError(Exception):
    """Base exception for the entire application."""


class DocumentProcessingError(RAGChatbotError):
    """Raised when PDF loading or splitting fails."""


class VectorStoreError(RAGChatbotError):
    """Raised when FAISS index operations fail."""


class LLMError(RAGChatbotError):
    """Raised when the DeepSeek LLM call fails."""


class RAGPipelineError(RAGChatbotError):
    """Raised when the full RAG pipeline fails."""


class ConfigurationError(RAGChatbotError):
    """Raised when required configuration values are missing or invalid."""
