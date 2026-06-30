"""
EmbeddingProvider — NVIDIA NIM embeddings for document indexing and retrieval.

NVIDIA's asymmetric embedding models require an `input_type` field in every
request body:
  • "passage" — for chunks being stored in the vector database
  • "query"   — for the user's question at retrieval time

Standard OpenAI embedding clients omit this field and receive HTTP 400.
This provider adds it and manages a persistent httpx.Client so TCP connections
are reused across batches, avoiding ~50-100 ms TLS handshake overhead per call.
"""

import logging
import time
from typing import List

import httpx
from langchain_core.embeddings import Embeddings

from app.core.config import EMBED_API_KEY, EMBED_BASE_URL, EMBED_MODEL

logger = logging.getLogger(__name__)

_EMBED_TIMEOUT    = 30   # seconds per HTTP call
_EMBED_BATCH_SIZE = 8    # small batches reduce GPU memory pressure on NVIDIA NIM
_EMBED_MAX_RETRY  = 3    # retries on transient 5xx
_EMBED_RETRY_BASE = 2.0  # seconds × attempt number


class NvidiaEmbeddings(Embeddings):
    """
    NVIDIA NIM embedding client with persistent keep-alive HTTP connection pool.

    Reuses TCP connections across batch calls — avoids a new TLS handshake
    (~50–100 ms) per batch. 5xx responses are retried with linear back-off.
    """

    def __init__(self, api_key: str, base_url: str, model: str) -> None:
        self._endpoint = base_url.rstrip("/") + "/embeddings"
        self._model    = model
        self._headers  = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type":  "application/json",
        }
        self._http = httpx.Client(
            timeout=_EMBED_TIMEOUT,
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=5),
        )

    def _post(self, texts: List[str], input_type: str) -> List[List[float]]:
        payload = {
            "input":      texts,
            "model":      self._model,
            "input_type": input_type,
            "truncate":   "END",
        }
        last_error: Exception | None = None
        for attempt in range(1, _EMBED_MAX_RETRY + 1):
            try:
                t    = time.perf_counter()
                resp = self._http.post(self._endpoint, json=payload, headers=self._headers)
                ms   = round((time.perf_counter() - t) * 1000)
            except httpx.TimeoutException as exc:
                last_error = exc
                logger.warning("Embedding timed out (attempt %d/%d)", attempt, _EMBED_MAX_RETRY)
            else:
                if resp.status_code == 200:
                    logger.debug("Embed batch n=%d type=%s %.0fms", len(texts), input_type, ms)
                    return [item["embedding"] for item in resp.json()["data"]]

                body = resp.text[:400]
                if resp.status_code >= 500 and attempt < _EMBED_MAX_RETRY:
                    delay = _EMBED_RETRY_BASE * attempt
                    logger.warning(
                        "Embedding HTTP %d (attempt %d/%d) — retry in %.0fs. %s",
                        resp.status_code, attempt, _EMBED_MAX_RETRY, delay, body,
                    )
                    time.sleep(delay)
                    continue

                raise RuntimeError(
                    f"Embedding API returned HTTP {resp.status_code}. Body: {body}"
                )

            if attempt < _EMBED_MAX_RETRY:
                time.sleep(_EMBED_RETRY_BASE * attempt)

        raise RuntimeError(
            f"Embedding API failed after {_EMBED_MAX_RETRY} attempts. Last: {last_error}"
        )

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed passages for storage — input_type='passage'."""
        t       = time.perf_counter()
        results: List[List[float]] = []
        for i in range(0, len(texts), _EMBED_BATCH_SIZE):
            results.extend(self._post(texts[i : i + _EMBED_BATCH_SIZE], "passage"))
        logger.info(
            "embed_documents: %d texts → %d batches in %.0fms",
            len(texts), -(-len(texts) // _EMBED_BATCH_SIZE), (time.perf_counter() - t) * 1000,
        )
        return results

    def embed_query(self, text: str) -> List[float]:
        """Embed a query for retrieval — input_type='query'."""
        t   = time.perf_counter()
        vec = self._post([text], "query")[0]
        logger.debug("embed_query: %.0fms", (time.perf_counter() - t) * 1000)
        return vec

    def __del__(self) -> None:
        try:
            self._http.close()
        except Exception:
            pass


# ── Singleton ─────────────────────────────────────────────────────────────────
_embeddings: NvidiaEmbeddings | None = None


def get_embeddings() -> NvidiaEmbeddings:
    """Return the cached NvidiaEmbeddings instance (initialised once at startup)."""
    global _embeddings
    if _embeddings is None:
        if not EMBED_API_KEY:
            logger.warning(
                "EMBED_API_KEY is not set — embedding calls will fail. "
                "Set EMBED_API_KEY in your .env or environment."
            )
        logger.info(
            "Initializing NVIDIA embeddings: model=%s endpoint=%s",
            EMBED_MODEL, EMBED_BASE_URL,
        )
        _embeddings = NvidiaEmbeddings(
            api_key=EMBED_API_KEY,
            base_url=EMBED_BASE_URL,
            model=EMBED_MODEL,
        )
    return _embeddings
