"""
LLM service — DeepSeek via LangChain + OpenAI-compatible API.

DeepSeek exposes an OpenAI-compatible REST API, so we can use
`langchain-openai`'s `ChatOpenAI` by overriding `base_url`.

`@lru_cache` ensures a single LLM client is shared across all requests,
keeping HTTP connection pools alive and avoiding re-initialisation overhead.
"""
from functools import lru_cache

from langchain_openai import ChatOpenAI

from app.config import get_settings
from app.core.logger import get_logger

settings = get_settings()
logger = get_logger(__name__)


@lru_cache(maxsize=1)
def get_llm() -> ChatOpenAI:
    """Return the singleton DeepSeek LLM client."""
    logger.info(
        f"Initialising DeepSeek LLM — model='{settings.DEEPSEEK_MODEL}', "
        f"temperature={settings.DEEPSEEK_TEMPERATURE}"
    )
    llm = ChatOpenAI(
        model=settings.DEEPSEEK_MODEL,
        api_key=settings.DEEPSEEK_API_KEY,        # type: ignore[arg-type]
        base_url=settings.DEEPSEEK_BASE_URL,
        max_tokens=settings.DEEPSEEK_MAX_TOKENS,
        temperature=settings.DEEPSEEK_TEMPERATURE,
        timeout=60,
        max_retries=3,
    )
    logger.info("DeepSeek LLM initialised")
    return llm
