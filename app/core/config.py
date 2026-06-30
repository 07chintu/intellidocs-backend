import os
import re

from dotenv import load_dotenv

load_dotenv()

# ── Groq LLM (chat + query routing) ──────────────────────────────────────────
# Chat model — used for RAG answers and general conversation.
# Router model — used only for query classification (fast, low latency).
GROQ_API_KEY        = os.getenv("GROQ_API_KEY", "")
GROQ_BASE_URL       = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
GROQ_MODEL          = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_ROUTER_MODEL   = os.getenv("GROQ_ROUTER_MODEL", "llama-3.1-8b-instant")
GROQ_TEMPERATURE    = float(os.getenv("GROQ_TEMPERATURE", "0.2"))
GROQ_MAX_TOKENS     = int(os.getenv("GROQ_MAX_TOKENS", "2048"))
GROQ_TIMEOUT        = int(os.getenv("GROQ_TIMEOUT", "30"))
GROQ_ROUTER_TIMEOUT = int(os.getenv("GROQ_ROUTER_TIMEOUT", "8"))

# ── NVIDIA NIM Embeddings ─────────────────────────────────────────────────────
# Separate provider — embeddings use NVIDIA's asymmetric model, which requires
# `input_type` in the request body (standard OpenAI clients omit it → HTTP 400).
EMBED_API_KEY  = os.getenv("EMBED_API_KEY", "")
EMBED_BASE_URL = os.getenv("EMBED_BASE_URL", "https://integrate.api.nvidia.com/v1")
EMBED_MODEL    = os.getenv("EMBED_MODEL", "nvidia/nv-embedqa-e5-v5")

# ── ChromaDB ──────────────────────────────────────────────────────────────────
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
COLLECTION_NAME    = "pdf_docs"

# ── CORS ──────────────────────────────────────────────────────────────────────
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(",")
    if o.strip()
]

# ── Retrieval ────────────────────────────────────────────────────────────────
TOP_K = 6  # number of chunks to retrieve per query

# L2 distance thresholds for NVIDIA nv-embedqa-e5-v5 (1024-dim, normalized).
# Relevant content from this model typically scores 0.3–1.3.
#
# SOURCE_THRESHOLD  — only chunks below this are shown as source citations.
# FALLBACK_THRESHOLD — only fall back to general LLM when the best chunk
#                      exceeds this (i.e. the store returned truly unrelated
#                      content). For DOCUMENT_QUERY we almost never want to
#                      fall back — the RAG prompt handles "not found" itself.
SOURCE_THRESHOLD   = 1.2
FALLBACK_THRESHOLD = 1.8

# Keep RELEVANCE_THRESHOLD as an alias so any other import still works.
RELEVANCE_THRESHOLD = SOURCE_THRESHOLD

# ── Document ingestion ───────────────────────────────────────────────────────
OCR_MIN_CHARS_PER_PAGE = 50
OCR_RENDER_DPI         = 300
CSV_ROWS_PER_DOC       = 80

# ── Supported file types: extension → human label ───────────────────────────
SUPPORTED_EXTENSIONS: dict[str, str] = {
    ".pdf":  "PDF",
    ".docx": "Word",
    ".doc":  "Word",
    ".txt":  "Text",
    ".md":   "Markdown",
    ".csv":  "CSV",
    ".xlsx": "Excel",
    ".xls":  "Excel",
    ".pptx": "PowerPoint",
    ".json": "JSON",
    ".xml":  "XML",
}

# ── Text-cleaning patterns ───────────────────────────────────────────────────
RE_HYPH_BREAK  = re.compile(r"(\w)-\s*\n\s*(\w)")
RE_MULTI_SPACE = re.compile(r"[ \t]{2,}")
RE_NOISE_LINE  = re.compile(r"^\s*[^\w\d\s|.\-,;:()/]{1,3}\s*$", re.MULTILINE)
RE_MULTI_NL    = re.compile(r"\n{3,}")

# ── Router heuristics ────────────────────────────────────────────────────────
GREETING_RE = re.compile(
    r"^(hi|hello|hey|howdy|greetings|yo|sup|"
    r"good\s*(morning|afternoon|evening|night)|"
    r"how are you|what'?s up|nice to meet you|"
    r"thanks|thank you|thx|ty|bye|goodbye|see you|"
    r"who are you|what can you do|what is your name|"
    r"are you an ai|what are you|help|can you help)[\s!?.,]*$",
    re.IGNORECASE,
)

DOC_RE = re.compile(
    r"\b(document|pdf|file|uploaded|attachment|policy|handbook|contract|invoice)\b|"
    r"\b(according to|based on|mentioned in|stated in|referenced in|cited in)\b|"
    r"\bin (this|the) (document|file|text|pdf|report|content)\b|"
    r"\bfrom (this|the) (document|file|pdf|report)\b|"
    r"\b(this|the) (document|pdf|file|report|text|content) (says?|shows?|states?|contains?|mentions?|describes?)\b|"
    r"\bon page\s*\d|\bappendix\b|\bclause\b|"
    r"\b(summarize|summarise|summarizing|summarising|summary)\b|"
    r"\bkey\s+(points?|takeaways?|findings?|insights?)\b|"
    r"\bmain\s+(points?|takeaways?|findings?|ideas?)\b|"
    r"\b(what does it (say|contain|discuss|cover|mention))\b",
    re.IGNORECASE,
)

# Questions that are clearly general knowledge regardless of uploaded documents.
GENERAL_KNOWLEDGE_RE = re.compile(
    r"^(what\s+is\s+(?!this|that|the\s+)|"
    r"what\s+are\s+(?!these|those|the\s+|this\s+)|"
    r"what\s+(exactly\s+)?(?:is|are)\s+(?!this|that|the\s+)|"
    r"explain\s+(?!this|that|the\s+above|it\b|how\s+it)|"
    r"how\s+does\s+(?!this|that|it\b)|"
    r"how\s+do\s+(?!these|those|i\s+use\s+this|i\s+use\s+that)|"
    r"define\s+(?!this|that)|"
    r"describe\s+(?!this|that|the\s+above|it\b)|"
    r"what'?s\s+(?!in\s+|the\s+difference\s+between\s+.{0,30}(document|file|report))|"
    r"tell\s+me\s+about\s+(?!this|that|the\s+)|"
    r"give\s+me\s+an?\s+overview\s+of\s+(?!this|that|the\s+)|"
    r"can\s+you\s+(?:explain|describe|tell\s+me\s+about)\s+(?!this|that|the\s+above|it\b)|"
    r"could\s+you\s+(?:explain|describe|tell\s+me\s+about)\s+(?!this|that|the\s+above|it\b)|"
    r"please\s+(?:explain|describe)\s+(?!this|that|the\s+above|it\b)|"
    r"i\s+(?:want|need|would\s+like)\s+to\s+(?:understand|know|learn)\s+(?:about\s+)?(?!this|that|the\s+)|"
    r"(?:teach|show)\s+me\s+(?:about\s+)?(?!this|that|the\s+)|"
    r"why\s+(?:is|are|does|do)\s+(?!this|that|the\s+|it\b)|"
    r"when\s+(?:was|were|did)\s+(?!this|that|the\s+|it\b)|"
    r"who\s+(?:is|are|was|were)\s+(?!responsible|in\s+charge|the\s+author|listed))",
    re.IGNORECASE,
)
