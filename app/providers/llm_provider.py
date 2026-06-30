"""
LLMProvider — Groq chat models for response generation and query routing.

Uses langchain_groq.ChatGroq which connects to Groq's inference API.
Two singleton instances are kept:

  _chat_llm   — full-capability model for RAG answers and general chat
                 (GROQ_MODEL, default: llama-3.3-70b-versatile)

  _router_llm — fast small model for query classification only
                 (GROQ_ROUTER_MODEL, default: llama-3.1-8b-instant)
                 Short timeout, single retry — failure falls back to heuristics.
"""

import logging

from langchain_groq import ChatGroq

from app.core.config import (
    GROQ_API_KEY,
    GROQ_MODEL,
    GROQ_ROUTER_MODEL,
    GROQ_TEMPERATURE,
    GROQ_MAX_TOKENS,
    GROQ_TIMEOUT,
    GROQ_ROUTER_TIMEOUT,
)

logger = logging.getLogger(__name__)

_chat_llm:   ChatGroq | None = None
_router_llm: ChatGroq | None = None


def _build_groq(
    model: str,
    temperature: float,
    max_tokens: int,
    max_retries: int,
    timeout: int,
) -> ChatGroq:
    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is not set. "
            "Add it to your .env file or Railway/Vercel environment variables."
        )
    return ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model_name=model,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        max_retries=max_retries,
    )


def get_chat_llm() -> ChatGroq:
    """Return the cached chat LLM (used for RAG answers and general conversation)."""
    global _chat_llm
    if _chat_llm is None:
        logger.info(
            "Initializing Groq chat LLM: model=%s timeout=%ds",
            GROQ_MODEL, GROQ_TIMEOUT,
        )
        _chat_llm = _build_groq(
            model=GROQ_MODEL,
            temperature=GROQ_TEMPERATURE,
            max_tokens=GROQ_MAX_TOKENS,
            max_retries=3,
            timeout=GROQ_TIMEOUT,
        )
    return _chat_llm


def get_router_llm() -> ChatGroq:
    """Return the cached router LLM (query classification only — short timeout, 1 retry)."""
    global _router_llm
    if _router_llm is None:
        logger.info(
            "Initializing Groq router LLM: model=%s timeout=%ds",
            GROQ_ROUTER_MODEL, GROQ_ROUTER_TIMEOUT,
        )
        _router_llm = _build_groq(
            model=GROQ_ROUTER_MODEL,
            temperature=0,
            max_tokens=10,
            max_retries=1,
            timeout=GROQ_ROUTER_TIMEOUT,
        )
    return _router_llm


def warm_up() -> None:
    """Pre-initialize both LLM singletons so the first request pays no init cost."""
    get_chat_llm()
    get_router_llm()
    logger.info(
        "Groq LLM clients pre-initialized (chat=%s  router=%s)",
        GROQ_MODEL, GROQ_ROUTER_MODEL,
    )


def reset_llm_cache() -> None:
    """Discard cached LLM instances (useful after config changes in tests)."""
    global _chat_llm, _router_llm
    _chat_llm   = None
    _router_llm = None
