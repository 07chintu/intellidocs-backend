from pydantic import BaseModel, Field


class Message(BaseModel):
    role: str     # "user" | "assistant"
    content: str = Field(max_length=10_000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10_000)
    history: list[Message] = Field(default=[], max_length=20)


class Source(BaseModel):
    filename:  str
    page:      int
    score:     float = 0.0
    file_type: str   = "PDF"


class ChatResponse(BaseModel):
    answer:      str
    sources:     list[Source] = []
    query_type:  str = "GENERAL_QUERY"
    metrics:     dict | None = None


class UploadResponse(BaseModel):
    message:       str
    chunks_stored: int
    filename:      str
    file_type:     str
    ocr_used:      bool = False
