import asyncio
import json
import logging
import time

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.agents.query_router import heuristic_classify, classify_with_llm
from app.core.config import SOURCE_THRESHOLD
from app.models.schemas import ChatRequest, ChatResponse, Source
from app.services.chat_service import stream_answer, answer_sync
from app.services.retrieval_service import retrieve
from app.vectorstore.store import has_documents

router = APIRouter()
logger = logging.getLogger(__name__)


async def _route_and_retrieve(request: ChatRequest, t0: float, metrics: dict):
    """
    Three-path routing strategy, fastest first:

    Path A — heuristic GENERAL  (≈0 ms)
        Greeting / no docs / general-knowledge pattern → skip retrieval entirely.

    Path B — heuristic DOCUMENT  (≈retrieval ms)
        Explicit doc keyword → retrieve immediately, no LLM call.

    Path C — ambiguous  (≈max(retrieval ms, LLM ms))
        Run retrieval + LLM router in parallel.
        If retrieval score is confident (< SOURCE_THRESHOLD), override to
        DOCUMENT_QUERY and discard the LLM result — saves the full LLM round-trip
        for the common case where the document clearly contains the answer.

    Returns (query_type, pre_retrieved | None).
    """
    has_docs = has_documents()

    # ── Path A / B: instant heuristic, no I/O ────────────────────────────────
    fast = heuristic_classify(request.question, has_docs)

    if fast == "GENERAL_QUERY":
        metrics["routing_ms"] = round((time.perf_counter() - t0) * 1000)
        logger.info("route: heuristic GENERAL_QUERY  %.0fms", metrics["routing_ms"])
        return "GENERAL_QUERY", None

    if fast == "DOCUMENT_QUERY":
        t_retr = time.perf_counter()
        pre    = await retrieve(request.question)
        metrics["retrieval_ms"] = round((time.perf_counter() - t_retr) * 1000)
        metrics["routing_ms"]   = round((time.perf_counter() - t0) * 1000)
        logger.info(
            "route+retrieve: heuristic DOCUMENT_QUERY  %.0fms",
            metrics["routing_ms"],
        )
        return "DOCUMENT_QUERY", pre

    # ── Path C: ambiguous — retrieval + LLM in parallel ──────────────────────
    t_retr  = time.perf_counter()
    results = await asyncio.gather(
        retrieve(request.question),
        classify_with_llm(request.question, has_docs, request.history),
    )
    dands, best_score, context = results[0]
    llm_type                   = results[1]
    metrics["retrieval_ms"] = round((time.perf_counter() - t_retr) * 1000)
    metrics["routing_ms"]   = round((time.perf_counter() - t0) * 1000)
    elapsed                 = metrics["routing_ms"]

    # Retrieval-confident override: trust the vector score over the LLM when
    # the match is strong — avoids misrouting on LLM timeout / ambiguous phrasing.
    if best_score <= SOURCE_THRESHOLD:
        if llm_type != "DOCUMENT_QUERY":
            logger.info(
                "route: score=%.3f → DOCUMENT_QUERY override (LLM said %s)  %dms",
                best_score, llm_type, elapsed,
            )
        else:
            logger.info(
                "route: score=%.3f → DOCUMENT_QUERY (LLM agreed)  %dms",
                best_score, elapsed,
            )
        return "DOCUMENT_QUERY", (dands, best_score, context)

    logger.info(
        "route: score=%.3f → %s (LLM)  %dms",
        best_score, llm_type, elapsed,
    )
    pre = (dands, best_score, context) if llm_type == "DOCUMENT_QUERY" else None
    return llm_type, pre


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    t0      = time.perf_counter()
    metrics = {}
    query_type, pre_retrieved = await _route_and_retrieve(request, t0, metrics)

    answer, raw_sources, answer_source = await answer_sync(
        request.question, query_type, request.history,
        pre_retrieved=pre_retrieved,
        t_request=t0,
        metrics_out=metrics,
    )
    metrics["total_ms"] = round((time.perf_counter() - t0) * 1000)
    sources = [Source(**s) for s in raw_sources]
    logger.info(
        "POST /chat  total=%dms  route=%dms  retr=%dms  llm=%dms  answered_by=%s  q=%r",
        metrics["total_ms"],
        metrics.get("routing_ms", 0),
        metrics.get("retrieval_ms", 0),
        metrics.get("llm_ms", 0),
        answer_source,
        request.question[:60],
    )
    return ChatResponse(answer=answer, sources=sources, query_type=answer_source, metrics=metrics)


@router.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    t0      = time.perf_counter()
    metrics = {}
    query_type, pre_retrieved = await _route_and_retrieve(request, t0, metrics)

    async def generate():
        yield f"data: {json.dumps({'type': 'meta', 'query_type': query_type})}\n\n"
        try:
            async for token, sources, answer_source in stream_answer(
                request.question, query_type, request.history,
                pre_retrieved=pre_retrieved,
                t_request=t0,
                metrics_out=metrics,
            ):
                if token is None:
                    metrics["total_ms"] = round((time.perf_counter() - t0) * 1000)
                    logger.info(
                        "POST /chat/stream  total=%dms  route=%dms  retr=%dms  "
                        "first_tok=%dms  stream=%dms  answered_by=%s  q=%r",
                        metrics["total_ms"],
                        metrics.get("routing_ms", 0),
                        metrics.get("retrieval_ms", 0),
                        metrics.get("first_token_ms", 0),
                        metrics.get("stream_ms", 0),
                        answer_source,
                        request.question[:60],
                    )
                    yield f"data: {json.dumps({'type': 'sources', 'sources': sources or [], 'query_type': answer_source, 'elapsed': round(metrics['total_ms'] / 1000, 2)})}\n\n"
                    yield f"data: {json.dumps({'type': 'metrics', **metrics})}\n\n"
                else:
                    yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
        except Exception as exc:
            msg = str(exc) or type(exc).__name__
            logger.error("Stream error: %r", exc)
            yield f"data: {json.dumps({'type': 'error', 'content': msg})}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
