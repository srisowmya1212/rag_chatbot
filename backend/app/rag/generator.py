"""
Answer Generator.

Builds a system + human prompt, injects retrieved context, and calls
DeepSeek via LangChain's async interface.

Prompt design:
  - System message constrains the model to the provided context only.
  - Human message delivers the numbered context blocks + question.
"""
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from app.core.logger import get_logger
from app.exceptions import LLMError
from app.services.llm_service import get_llm

logger = get_logger(__name__)

# ── Prompt templates ──────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are a knowledgeable and professional AI assistant.
Your job is to answer the user's question using ONLY the context documents provided below.

Rules you must follow:
1. Base your answer exclusively on the provided context. Never invent facts.
2. If the answer cannot be found in the context, respond with:
   "I couldn't find a clear answer to your question in the available documents."
3. Be concise, accurate, and professional.
4. When useful, reference which document or page you used.
5. Use bullet points or numbered lists when it improves clarity.\
"""

_HUMAN_PROMPT = """\
─── Context Documents ────────────────────────────────────────────

{context}

─────────────────────────────────────────────────────────────────

Question: {question}
"""

_PROMPT = ChatPromptTemplate.from_messages([
    ("system", _SYSTEM_PROMPT),
    ("human", _HUMAN_PROMPT),
])


class AnswerGenerator:
    def __init__(self) -> None:
        self._llm = get_llm()
        self._chain = _PROMPT | self._llm

    def _format_context(self, documents: list[Document]) -> str:
        """Format retrieved chunks into a numbered, readable context block."""
        parts: list[str] = []
        for i, doc in enumerate(documents, start=1):
            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", "?")
            # Show only the source filename, not the full OS path
            import os
            source = os.path.basename(source)
            parts.append(
                f"[{i}] Source: {source} | Page: {page}\n"
                f"{doc.page_content.strip()}"
            )
        return "\n\n".join(parts)

    async def generate(self, question: str, documents: list[Document]) -> str:
        """
        Generate an answer grounded in the retrieved context.

        Args:
            question: The user's question.
            documents: Retrieved Document chunks from FAISS.

        Returns:
            The LLM-generated answer string.
        """
        if not documents:
            return (
                "I don't have any relevant documents loaded to answer your question. "
                "Please upload PDF documents first."
            )

        context = self._format_context(documents)
        logger.debug(
            f"Sending {len(documents)} chunks to DeepSeek "
            f"(context ~{len(context)} chars)"
        )

        try:
            response = await self._chain.ainvoke(
                {"context": context, "question": question}
            )
            answer: str = response.content
            logger.debug(f"Received answer (~{len(answer)} chars)")
            return answer
        except Exception as exc:
            logger.error(f"DeepSeek LLM call failed: {exc}")
            raise LLMError(f"LLM generation failed: {exc}") from exc
