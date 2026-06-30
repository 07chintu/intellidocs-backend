"""
Query Router — two-stage classifier.

Stage 1: heuristic_classify() — pure Python, zero I/O, returns immediately.
  Greetings / chitchat        → GENERAL_QUERY
  No documents in the store   → GENERAL_QUERY
  Explicit document keywords  → DOCUMENT_QUERY
  General knowledge question  → GENERAL_QUERY
  Ambiguous                   → None  (caller must escalate)

Stage 2: classify_with_llm() — single LLM call for ambiguous queries.
  Recent conversation history is injected so follow-ups route correctly.

classify_query() wraps both stages for callers that don't need to split them.
"""

import asyncio
import logging

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app.core.config import (
    GREETING_RE,
    DOC_RE,
    GENERAL_KNOWLEDGE_RE,
    GROQ_ROUTER_TIMEOUT,
)
from app.models.schemas import Message
from app.providers.llm_provider import get_router_llm

logger = logging.getLogger(__name__)

_ROUTER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a query router for a document Q&A assistant.\n"
        "Decide whether the user's question requires searching UPLOADED FILES "
        "or can be answered from general world knowledge.\n\n"
        "Key distinction:\n"
        "  DOCUMENT — requires data that only exists inside a specific uploaded file: "
        "employee names, company policies, contract clauses, report figures, "
        "invoice details, proprietary tables, specific meeting notes, etc.\n"
        "  GENERAL  — publicly known information: programming concepts, science, "
        "math, history, how technologies work, definitions, tutorials, etc.\n\n"
        "Reply with EXACTLY one word — no punctuation, no explanation:\n\n"
        "Examples:\n"
        "  'What are the company holidays?' → DOCUMENT\n"
        "  'List all employees in the HR sheet' → DOCUMENT\n"
        "  'What does the contract say about termination?' → DOCUMENT\n"
        "  'Give me the key findings from the report' → DOCUMENT\n"
        "  'What is Python?' → GENERAL\n"
        "  'Explain LangChain' → GENERAL\n"
        "  'How does machine learning work?' → GENERAL\n"
        "  'What is a transformer model?' → GENERAL\n"
        "  'Explain transformers in NLP' → GENERAL\n"
        "  'How do I write a REST API?' → GENERAL\n"
        "  'What is the difference between SQL and NoSQL?' → GENERAL\n"
        "  'Who invented the telephone?' → GENERAL\n"
        "  'How does JWT authentication work?' → GENERAL\n"
        "  'What is FastAPI?' → GENERAL\n"
        "  'Explain Docker containers' → GENERAL\n"
        "  'Can you explain what recursion is?' → GENERAL\n"
        "  'Could you describe how neural networks work?' → GENERAL\n"
        "  'Tell me about the history of the internet' → GENERAL\n"
        "  'Why is Python popular?' → GENERAL\n"
        "  'When was JavaScript invented?' → GENERAL\n"
        "  'Who created Linux?' → GENERAL\n"
        "  'I want to understand microservices' → GENERAL\n"
        "  'Teach me about async programming' → GENERAL",
    ),
    ("human", "Question: {question}\nAnswer:"),
])


def _build_classify_question(question: str, history: list[Message] | None) -> str:
    if not history:
        return question
    recent = history[-2:]
    lines  = []
    for m in recent:
        label   = "User" if m.role == "user" else "Assistant"
        snippet = m.content[:300].replace("\n", " ")
        lines.append(f"{label}: {snippet}")
    lines.append(f"Follow-up question: {question}")
    return "\n".join(lines)


# ── Public Stage-1 ────────────────────────────────────────────────────────────

def heuristic_classify(question: str, has_docs: bool) -> str | None:
    """
    Fast heuristic router — pure Python, no I/O.
    Returns GENERAL_QUERY / DOCUMENT_QUERY, or None when the query is ambiguous
    and the caller must escalate to classify_with_llm().
    """
    q = question.strip()
    if GREETING_RE.match(q):
        logger.info("Router heuristic → GENERAL_QUERY  (greeting)")
        return "GENERAL_QUERY"
    if not has_docs:
        logger.info("Router heuristic → GENERAL_QUERY  (no documents)")
        return "GENERAL_QUERY"
    if DOC_RE.search(q):
        logger.info("Router heuristic → DOCUMENT_QUERY (doc keyword)")
        return "DOCUMENT_QUERY"
    if GENERAL_KNOWLEDGE_RE.match(q):
        logger.info("Router heuristic → GENERAL_QUERY  (general knowledge)")
        return "GENERAL_QUERY"
    logger.info("Router heuristic → ambiguous — escalating to LLM")
    return None


# ── Public Stage-2 ────────────────────────────────────────────────────────────

async def classify_with_llm(
    question: str,
    has_docs: bool,
    history: list[Message] | None = None,
) -> str:
    """
    LLM-only classification — skips heuristics.
    Call this when heuristic_classify() returned None.
    """
    wall = GROQ_ROUTER_TIMEOUT * 2 + 2
    classify_q = _build_classify_question(question.strip(), history)
    try:
        chain  = _ROUTER_PROMPT | get_router_llm() | StrOutputParser()
        result = await asyncio.wait_for(
            chain.ainvoke({"question": classify_q}),
            timeout=wall,
        )
        word = result.strip().upper().split()[0] if result.strip() else ""
        if "DOCUMENT" in word:
            logger.info("Router LLM → DOCUMENT_QUERY  (raw: %r)", result.strip())
            return "DOCUMENT_QUERY"
        if "GENERAL" in word:
            logger.info("Router LLM → GENERAL_QUERY   (raw: %r)", result.strip())
            return "GENERAL_QUERY"
        logger.warning("Router LLM unexpected %r — heuristic fallback", result.strip())
    except asyncio.TimeoutError:
        logger.warning("Router LLM timed out after %ds — heuristic fallback", wall)
    except Exception as exc:
        logger.warning("Router LLM failed (%s) — heuristic fallback", exc)

    return "GENERAL_QUERY" if not has_docs else "DOCUMENT_QUERY"


# ── Combined convenience wrapper ─────────────────────────────────────────────

async def classify_query(
    question: str,
    has_docs: bool,
    history: list[Message] | None = None,
) -> str:
    """Heuristics first, LLM only if ambiguous."""
    fast = heuristic_classify(question, has_docs)
    if fast is not None:
        return fast
    return await classify_with_llm(question, has_docs, history)
