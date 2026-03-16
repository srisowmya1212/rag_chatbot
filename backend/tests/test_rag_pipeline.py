"""
Tests for the RAG pipeline components.

Uses mocks to isolate unit behaviour without:
  - Real FAISS index
  - Real sentence-transformers model
  - Real DeepSeek API calls
"""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.documents import Document

from app.rag.retriever import DocumentRetriever
from app.rag.generator import AnswerGenerator


# ── DocumentRetriever ─────────────────────────────────────────────────────────

class TestDocumentRetriever:
    def _make_doc(self, content: str, source: str = "test.pdf", page: int = 1) -> Document:
        return Document(page_content=content, metadata={"source": source, "page": page})

    def test_retrieve_returns_results(self):
        mock_vs = MagicMock()
        mock_vs.similarity_search.return_value = [
            (self._make_doc("Refunds take 5–7 business days."), 0.3),
            (self._make_doc("Contact support@example.com."), 0.8),
        ]
        retriever = DocumentRetriever(mock_vs)
        results = retriever.retrieve("What is the refund policy?", k=2)
        assert len(results) == 2

    def test_retrieve_filters_by_threshold(self):
        """Chunks above the similarity threshold should be filtered out."""
        mock_vs = MagicMock()
        mock_vs.similarity_search.return_value = [
            (self._make_doc("Relevant chunk"), 0.4),
            (self._make_doc("Irrelevant chunk"), 9.9),  # Very high L2 distance
        ]
        retriever = DocumentRetriever(mock_vs)

        with patch("app.rag.retriever.settings") as mock_settings:
            mock_settings.TOP_K_RETRIEVAL = 5
            mock_settings.SIMILARITY_THRESHOLD = 1.5
            results = retriever.retrieve("query", k=2)

        # Only the first chunk passes the threshold
        assert len(results) == 1
        assert results[0][0].page_content == "Relevant chunk"

    def test_retrieve_falls_back_when_all_filtered(self):
        """If every chunk fails the threshold, all are returned to avoid empty context."""
        mock_vs = MagicMock()
        mock_vs.similarity_search.return_value = [
            (self._make_doc("Chunk A"), 5.0),
            (self._make_doc("Chunk B"), 6.0),
        ]
        retriever = DocumentRetriever(mock_vs)

        with patch("app.rag.retriever.settings") as mock_settings:
            mock_settings.TOP_K_RETRIEVAL = 5
            mock_settings.SIMILARITY_THRESHOLD = 1.0  # Stricter than any result
            results = retriever.retrieve("query")

        assert len(results) == 2  # Full fallback


# ── AnswerGenerator ───────────────────────────────────────────────────────────

class TestAnswerGenerator:
    def _make_doc(self, text: str) -> Document:
        return Document(page_content=text, metadata={"source": "policy.pdf", "page": 2})

    @pytest.mark.asyncio
    async def test_generate_returns_answer(self):
        docs = [self._make_doc("Refunds take 5–7 business days after approval.")]

        with patch("app.rag.generator.get_llm") as mock_get_llm:
            mock_llm = MagicMock()
            mock_chain = MagicMock()
            mock_chain.ainvoke = AsyncMock(
                return_value=MagicMock(content="Refunds take 5–7 business days.")
            )
            mock_get_llm.return_value = mock_llm

            generator = AnswerGenerator()
            generator._chain = mock_chain

            answer = await generator.generate("What is the refund timeline?", docs)

        assert "5–7" in answer

    @pytest.mark.asyncio
    async def test_generate_no_docs_returns_message(self):
        generator = AnswerGenerator.__new__(AnswerGenerator)
        answer = await generator.generate("question", [])
        assert "upload" in answer.lower() or "document" in answer.lower()

    def test_format_context_includes_source(self):
        generator = AnswerGenerator.__new__(AnswerGenerator)
        docs = [self._make_doc("Some content")]
        context = generator._format_context(docs)
        assert "policy.pdf" in context
        assert "Some content" in context


# ── Chat API ──────────────────────────────────────────────────────────────────

class TestChatEndpoint:
    def test_chat_requires_api_key(self, client):
        response = client.post("/api/v1/chat", json={"question": "Hello?"})
        assert response.status_code == 403

    def test_chat_rejects_empty_question(self, client, api_headers):
        response = client.post(
            "/api/v1/chat",
            json={"question": ""},
            headers=api_headers,
        )
        assert response.status_code == 422  # Pydantic min_length validation

    def test_chat_question_too_long(self, client, api_headers):
        response = client.post(
            "/api/v1/chat",
            json={"question": "x" * 2001},
            headers=api_headers,
        )
        assert response.status_code == 422
