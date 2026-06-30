import logging
import time

from langchain_chroma import Chroma

from app.core.config import (
    CHROMA_PERSIST_DIR,
    COLLECTION_NAME,
)
from app.providers.embedding_provider import get_embeddings

logger = logging.getLogger(__name__)

_HAS_DOCS_TTL = 30.0  # seconds

_vs_cache:       Chroma | None                = None
_has_docs_cache: tuple[bool, float] | None    = None


def get_vectorstore() -> Chroma:
    global _vs_cache
    if _vs_cache is None:
        _vs_cache = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=get_embeddings(),
            persist_directory=CHROMA_PERSIST_DIR,
        )
    return _vs_cache


def invalidate_vs_cache() -> None:
    global _vs_cache, _has_docs_cache
    _vs_cache        = None
    _has_docs_cache  = None


def notify_docs_added() -> None:
    """Mark docs as present after a successful add_documents call."""
    global _has_docs_cache
    _has_docs_cache = (True, time.monotonic())


def has_documents() -> bool:
    global _has_docs_cache
    now = time.monotonic()
    if _has_docs_cache is not None:
        val, ts = _has_docs_cache
        if now - ts < _HAS_DOCS_TTL:
            return val
    try:
        result = get_vectorstore()._collection.count() > 0
        _has_docs_cache = (result, now)
        return result
    except Exception:
        return False
