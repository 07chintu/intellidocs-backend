import asyncio
import logging
import time

from app.core.config import TOP_K, SOURCE_THRESHOLD, FALLBACK_THRESHOLD
from app.vectorstore.store import get_vectorstore

logger = logging.getLogger(__name__)


def build_sources(docs_and_scores: list) -> list[dict]:
    return [
        {
            "filename":  d.metadata.get("source_filename", d.metadata.get("source", "unknown")),
            "page":      int(d.metadata.get("page", 0)) + 1,
            "score":     round(float(s), 3),
            "file_type": d.metadata.get("file_type", "PDF"),
        }
        for d, s in docs_and_scores
    ]


def build_context(docs_and_scores: list) -> str:
    ordered = sorted(docs_and_scores, key=lambda x: int(x[0].metadata.get("page", 0)))
    parts   = []
    for d, s in ordered:
        src = d.metadata.get("source_filename", "document")
        pg  = int(d.metadata.get("page", 0)) + 1
        ocr = " [OCR]" if d.metadata.get("ocr") else ""
        sht = f", Sheet: {d.metadata['sheet']}" if "sheet" in d.metadata else ""
        parts.append(f"[{src} — Page {pg}{sht}{ocr}]\n{d.page_content}")
    return "\n\n---\n\n".join(parts)


async def retrieve(question: str) -> tuple[list, float, str]:
    """
    Search the vector store for chunks relevant to *question*.

    Returns:
        docs_and_scores : list of (Document, float) — all retrieved chunks
        best_score      : lowest (most relevant) L2 distance; inf if store empty
        context         : context string built from ALL retrieved chunks
    """
    t     = time.perf_counter()
    vs    = get_vectorstore()
    dands = await asyncio.to_thread(vs.similarity_search_with_score, question, TOP_K)
    r_ms  = round((time.perf_counter() - t) * 1000)

    if not dands:
        logger.info("Retrieval %dms | store is empty — 0 chunks", r_ms)
        return [], float("inf"), ""

    best = min(s for _, s in dands)

    if best <= SOURCE_THRESHOLD:
        verdict = "CONFIDENT"
    elif best <= FALLBACK_THRESHOLD:
        verdict = "BORDERLINE — using document context"
    else:
        verdict = "LOW — falling back to general LLM"

    logger.info(
        "Retrieval %dms | chunks=%d  best=%.3f  src_threshold=%.1f  fallback_threshold=%.1f  → %s",
        r_ms, len(dands), best, SOURCE_THRESHOLD, FALLBACK_THRESHOLD, verdict,
    )

    for i, (d, s) in enumerate(dands):
        ocr_tag = "[OCR] " if d.metadata.get("ocr") else ""
        src     = d.metadata.get("source_filename", "?")
        preview = d.page_content[:80].replace("\n", " ")
        flag    = "✓" if s <= SOURCE_THRESHOLD else ("~" if s <= FALLBACK_THRESHOLD else "✗")
        logger.debug("  [%s] chunk[%d] score=%.3f %ssrc=%r | %r", flag, i, s, ocr_tag, src, preview)

    # Always build context — the RAG prompt says "not found in document" when
    # the context doesn't contain the answer.  Never silence context here.
    context = build_context(dands)
    return dands, best, context


def has_usable_context(best_score: float) -> bool:
    """True when at least one chunk was retrieved and it's not completely unrelated."""
    return best_score <= FALLBACK_THRESHOLD
