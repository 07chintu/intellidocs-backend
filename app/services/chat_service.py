"""
ChatService — unified streaming and non-streaming answer generation.
"""

import logging
import time
from typing import AsyncGenerator

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

from app.core.config import SOURCE_THRESHOLD
from app.models.schemas import Message
from app.providers.llm_provider import get_chat_llm
from app.services.retrieval_service import retrieve, build_sources, has_usable_context

logger = logging.getLogger(__name__)

# ── Prompts ───────────────────────────────────────────────────────────────────
RAG_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a precise document assistant. Answer ONLY using the context provided below.\n\n"
        "Rules:\n"
        "1. TABLES — reproduce every row and column as a markdown table. "
        "Never omit rows, never abbreviate with '...' or 'etc.'.\n"
        "2. LISTS — include every item. Do not truncate.\n"
        "3. NUMBERS / DATES — copy them exactly as written; never paraphrase or round.\n"
        "4. MULTIPLE SECTIONS — if the answer spans several context sections, "
        "merge them into one complete, coherent answer.\n"
        "5. CITATIONS — note the page or source in parentheses when helpful, "
        "e.g. '(Page 2 of report.pdf)'.\n"
        "6. NOT FOUND — say 'This information was not found in the uploaded document.' "
        "ONLY if you have checked every context section and none contains the data. "
        "Never say this when the context clearly contains the answer.\n"
        "7. FOLLOW-UPS — when the user refers to 'the above', 'that code', 'this', "
        "'it', 'previous answer', etc., use the conversation history to resolve the "
        "reference before answering.\n\n"
        "Context:\n{context}",
    ),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}"),
])

GENERAL_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful, friendly AI assistant. Answer questions clearly and concisely.\n"
        "When the user refers to 'the above', 'that code', 'previous answer', 'this', 'it', "
        "or similar references, use the conversation history to understand what they mean.\n"
        "If the user asks about a specific document or file, suggest they upload it first.",
    ),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}"),
])

# ── History formatting ────────────────────────────────────────────────────────
_MAX_HISTORY_MESSAGES = 8
_MAX_CHARS_PER_MSG    = 1500


def _format_history(history: list[Message]) -> list:
    trimmed = history[-_MAX_HISTORY_MESSAGES:] if history else []
    result  = []
    for m in trimmed:
        content = m.content[:_MAX_CHARS_PER_MSG]
        result.append(
            HumanMessage(content=content) if m.role == "user" else AIMessage(content=content)
        )
    return result


def _select_sources(dands: list) -> list[dict]:
    confident = [(d, s) for d, s in dands if s <= SOURCE_THRESHOLD]
    return build_sources(confident if confident else dands[:1])


_PreRetrieved = tuple[list, float, str]


async def _get_retrieval(question: str, pre_retrieved: _PreRetrieved | None) -> _PreRetrieved:
    if pre_retrieved is not None:
        return pre_retrieved
    return await retrieve(question)


# ── Streaming ─────────────────────────────────────────────────────────────────
async def stream_answer(
    question: str,
    query_type: str,
    history: list[Message] | None = None,
    *,
    pre_retrieved: _PreRetrieved | None = None,
    t_request: float | None = None,
    metrics_out: dict | None = None,
) -> AsyncGenerator[tuple[str | None, list | None, str | None], None]:
    """
    Yields (token, None, None) while streaming, then (None, sources, query_type).

    t_request: time.perf_counter() at HTTP request arrival.
    metrics_out: optional dict populated with timing keys:
        retrieval_ms, prompt_ms, first_token_ms, stream_ms
    """
    _m  = metrics_out if metrics_out is not None else {}
    t0  = t_request if t_request is not None else time.perf_counter()
    lc_history = _format_history(history or [])
    llm = get_chat_llm()

    if query_type == "DOCUMENT_QUERY":
        t_ret                      = time.perf_counter()
        dands, best_score, context = await _get_retrieval(question, pre_retrieved)
        _m["retrieval_ms"] = round((time.perf_counter() - t_ret) * 1000) if pre_retrieved is None else 0
        logger.info(
            "retrieval[%s]: %.0fms  best=%.3f  chunks=%d",
            "pre-fetched" if pre_retrieved is not None else "live",
            _m["retrieval_ms"], best_score, len(dands),
        )

        if not has_usable_context(best_score):
            logger.info("no usable context (score=%.3f) → general LLM", best_score)
            async for item in _stream_general(question, lc_history, llm, t0, _m):
                yield item
            return

        sources = _select_sources(dands)
        logger.info(
            "RAG: score=%.3f  chunks=%d  sources_shown=%d",
            best_score, len(dands), len(sources),
        )

        t_prompt = time.perf_counter()
        msgs     = RAG_PROMPT.format_messages(
            context=context, question=question, history=lc_history,
        )
        _m["prompt_ms"] = round((time.perf_counter() - t_prompt) * 1000)
        logger.info("prompt_build: %.0fms", _m["prompt_ms"])

        t_stream_start = time.perf_counter()
        first = True
        async for chunk in llm.astream(msgs):
            if chunk.content:
                if first:
                    _m["first_token_ms"] = round((time.perf_counter() - t0) * 1000)
                    t_stream_start = time.perf_counter()
                    logger.info("first_token: %.0fms", _m["first_token_ms"])
                    first = False
                yield chunk.content, None, None

        _m["stream_ms"] = round((time.perf_counter() - t_stream_start) * 1000)
        logger.info("stream_done: total=%.0fms  stream=%.0fms", (time.perf_counter() - t0) * 1000, _m["stream_ms"])
        yield None, sources, "DOCUMENT_QUERY"

    else:
        async for item in _stream_general(question, lc_history, llm, t0, _m):
            yield item


async def _stream_general(
    question: str,
    lc_history: list,
    llm,
    t0: float,
    metrics_out: dict,
) -> AsyncGenerator[tuple, None]:
    msgs  = GENERAL_PROMPT.format_messages(question=question, history=lc_history)
    t_stream_start = time.perf_counter()
    first = True
    async for chunk in llm.astream(msgs):
        if chunk.content:
            if first:
                metrics_out["first_token_ms"] = round((time.perf_counter() - t0) * 1000)
                t_stream_start = time.perf_counter()
                logger.info("first_token: %.0fms", metrics_out["first_token_ms"])
                first = False
            yield chunk.content, None, None
    metrics_out["stream_ms"] = round((time.perf_counter() - t_stream_start) * 1000)
    logger.info("stream_done: total=%.0fms  stream=%.0fms", (time.perf_counter() - t0) * 1000, metrics_out["stream_ms"])
    yield None, [], "GENERAL_QUERY"


# ── Non-streaming ─────────────────────────────────────────────────────────────
async def answer_sync(
    question: str,
    query_type: str,
    history: list[Message] | None = None,
    *,
    pre_retrieved: _PreRetrieved | None = None,
    t_request: float | None = None,
    metrics_out: dict | None = None,
) -> tuple[str, list[dict], str]:
    _m  = metrics_out if metrics_out is not None else {}
    t0  = t_request if t_request is not None else time.perf_counter()
    lc_history = _format_history(history or [])
    llm = get_chat_llm()

    if query_type == "DOCUMENT_QUERY":
        t_ret = time.perf_counter()
        dands, best_score, context = await _get_retrieval(question, pre_retrieved)
        _m["retrieval_ms"] = round((time.perf_counter() - t_ret) * 1000) if pre_retrieved is None else 0
        logger.info(
            "retrieval[%s]: best=%.3f  chunks=%d",
            "pre-fetched" if pre_retrieved is not None else "live",
            best_score, len(dands),
        )

        if not has_usable_context(best_score):
            logger.info("no usable context (score=%.3f) → general LLM", best_score)
            text = await _answer_general(question, lc_history, llm, t0, _m)
            return text, [], "GENERAL_QUERY"

        sources  = _select_sources(dands)
        t_prompt = time.perf_counter()
        msgs     = RAG_PROMPT.format_messages(
            context=context, question=question, history=lc_history,
        )
        _m["prompt_ms"] = round((time.perf_counter() - t_prompt) * 1000)
        logger.info("prompt_build: %.0fms", _m["prompt_ms"])

        t_llm    = time.perf_counter()
        response = await llm.ainvoke(msgs)
        _m["llm_ms"] = round((time.perf_counter() - t_llm) * 1000)
        answer   = response.content
        logger.info("answer_sync[RAG]: total=%.0fms  llm=%.0fms", (time.perf_counter() - t0) * 1000, _m["llm_ms"])
        return answer, sources, "DOCUMENT_QUERY"

    return await _answer_general(question, lc_history, llm, t0, _m), [], "GENERAL_QUERY"


async def _answer_general(
    question: str,
    lc_history: list,
    llm,
    t0: float,
    metrics_out: dict,
) -> str:
    msgs = GENERAL_PROMPT.format_messages(question=question, history=lc_history)
    t_llm = time.perf_counter()
    response = await llm.ainvoke(msgs)
    metrics_out["llm_ms"] = round((time.perf_counter() - t_llm) * 1000)
    logger.info("answer_sync[general]: total=%.0fms  llm=%.0fms", (time.perf_counter() - t0) * 1000, metrics_out["llm_ms"])
    return response.content
