import asyncio
import logging
import os
import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import SUPPORTED_EXTENSIONS
from app.models.schemas import UploadResponse
from app.services.document_service import load_document
from app.vectorstore.store import get_vectorstore, has_documents, invalidate_vs_cache, notify_docs_added

router = APIRouter()
logger = logging.getLogger(__name__)

_MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB

# Splitters live here — they're pure Python, no network dependency.
_text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200, chunk_overlap=250,
    separators=["\n\n", "\n", ". ", " ", ""],
)
_ocr_splitter = RecursiveCharacterTextSplitter(
    chunk_size=3000, chunk_overlap=300,
    separators=["\n\n", "\n", " ", ""],
)


@router.post("/upload", response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...)):
    ext = Path(file.filename).suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS.keys()))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Supported: {supported}",
        )

    suffix   = ext if ext else ".tmp"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            shutil.copyfileobj(file.file, tmp)
            size = tmp.tell()

        if size > _MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="File too large (max 50 MB).")

        try:
            pages = await asyncio.to_thread(load_document, tmp_path, file.filename, ext)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

        if not pages:
            raise HTTPException(
                status_code=422,
                detail="File appears to be empty or contains no extractable text.",
            )

        ocr_pages     = [p for p in pages if p.metadata.get("ocr")]
        regular_pages = [p for p in pages if not p.metadata.get("ocr")]

        chunks: list[Document] = []
        if regular_pages:
            chunks.extend(_text_splitter.split_documents(regular_pages))
        if ocr_pages:
            chunks.extend(_ocr_splitter.split_documents(ocr_pages))

        for chunk in chunks:
            chunk.metadata.setdefault("source_filename", file.filename)
            chunk.metadata.setdefault("file_type", SUPPORTED_EXTENSIONS[ext])

        chunks = [c for c in chunks if c.page_content.strip()]

        total_chars = sum(len(c.page_content) for c in chunks)
        logger.info(
            "Ingestion '%s': %d page(s) → %d chunk(s), %d total chars (%s)",
            file.filename, len(pages), len(chunks), total_chars,
            "OCR" if ocr_pages else "text",
        )
        for i, c in enumerate(chunks[:3]):
            preview = c.page_content[:80].replace("\n", " ")
            logger.info("  chunk[%d] %dch | %r", i, len(c.page_content), preview)

        if not chunks:
            raise HTTPException(
                status_code=422,
                detail="File was processed but no text could be extracted from its content.",
            )

        vs = get_vectorstore()
        try:
            await asyncio.to_thread(vs.add_documents, chunks)
            notify_docs_added()
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Embedding failed: {exc}")
        file_type = SUPPORTED_EXTENSIONS[ext]
        ocr_used  = any(c.metadata.get("ocr") for c in chunks)
        logger.info(
            "Uploaded '%s' (%s%s) → %d chunks",
            file.filename, file_type, "·OCR" if ocr_used else "", len(chunks),
        )

        if ocr_used:
            message = (
                f"Scanned PDF detected — OCR applied. "
                f"{len(chunks)} chunks indexed and ready to search."
            )
        else:
            message = f"{file_type} processed and indexed successfully."

        return UploadResponse(
            message=message,
            chunks_stored=len(chunks),
            filename=file.filename,
            file_type=file_type,
            ocr_used=ocr_used,
        )
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


@router.get("/documents")
def list_documents():
    if not has_documents():
        return {"documents": []}
    try:
        vs     = get_vectorstore()
        result = vs._collection.get(include=["metadatas"])
        seen: dict[str, dict] = {}
        for meta in result["metadatas"]:
            name = meta.get("source_filename", "unknown")
            if name not in seen:
                seen[name] = {
                    "filename":  name,
                    "chunks":    0,
                    "file_type": meta.get("file_type", "PDF"),
                }
            seen[name]["chunks"] += 1
        return {"documents": list(seen.values())}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.delete("/reset")
def reset_vectorstore():
    try:
        vs = get_vectorstore()
        # Delete the whole collection so its dimension metadata is gone.
        # Deleting only documents leaves the old dim= setting locked in place,
        # which causes a 503 when re-uploading with a different embedding model.
        vs._client.delete_collection(vs._collection.name)
        invalidate_vs_cache()
        logger.info("Vector store collection deleted and cache cleared")
        return {"message": "Vector store cleared."}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
