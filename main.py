import logging
import warnings
from contextlib import asynccontextmanager

warnings.filterwarnings("ignore", category=DeprecationWarning)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import chat, documents
from app.providers.llm_provider import warm_up
from app.providers.embedding_provider import get_embeddings
from app.core.config import (
    ALLOWED_ORIGINS,
    GROQ_API_KEY,
    GROQ_MODEL,
    GROQ_ROUTER_MODEL,
    GROQ_TIMEOUT,
    GROQ_ROUTER_TIMEOUT,
    EMBED_API_KEY,
    EMBED_BASE_URL,
    EMBED_MODEL,
)

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)

_startup_logger = logging.getLogger("startup")


def _validate_config() -> None:
    errors = []
    if not GROQ_API_KEY:
        errors.append("GROQ_API_KEY is not set — add it to .env")
    if not EMBED_API_KEY:
        errors.append("EMBED_API_KEY is not set — add it to .env")
    if not EMBED_BASE_URL:
        errors.append("EMBED_BASE_URL is not set")
    if not EMBED_MODEL:
        errors.append("EMBED_MODEL is not set")

    if errors:
        for msg in errors:
            _startup_logger.error("Config error: %s", msg)
        raise RuntimeError(
            "Application cannot start due to missing configuration:\n"
            + "\n".join(f"  • {e}" for e in errors)
        )

    _startup_logger.info(
        "Config OK — Groq LLM: chat=%s  router=%s  (timeout=%ds / %ds)",
        GROQ_MODEL, GROQ_ROUTER_MODEL, GROQ_TIMEOUT, GROQ_ROUTER_TIMEOUT,
    )
    _startup_logger.info(
        "Config OK — NVIDIA Embed: %s @ %s",
        EMBED_MODEL, EMBED_BASE_URL,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    _validate_config()
    warm_up()       # pre-initialize Groq LLM singletons
    get_embeddings()  # pre-initialize NVIDIA embedding client + HTTP connection pool
    yield


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="IntelliDocs AI", version="6.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat.router)
app.include_router(documents.router)


@app.get("/")
def root():
    return {"status": "IntelliDocs AI is running", "version": "6.0.0"}
