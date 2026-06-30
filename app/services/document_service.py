"""
DocumentService — file loading and text extraction for all supported formats.

Optional-dependency libraries are imported at module level so that the first
upload request does not pay the cold-import cost.  Missing libraries raise a
descriptive ValueError when their loader is actually called.
"""

import csv
import io
import json
import logging
import os
import platform
import xml.etree.ElementTree as ET
from datetime import datetime

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from app.core.config import (
    OCR_MIN_CHARS_PER_PAGE,
    OCR_RENDER_DPI,
    CSV_ROWS_PER_DOC,
    RE_HYPH_BREAK,
    RE_MULTI_SPACE,
    RE_NOISE_LINE,
    RE_MULTI_NL,
)

logger = logging.getLogger(__name__)

# ── Optional format libraries — pre-imported at startup ─────────────────────
try:
    import docx as _docx_lib
except ImportError:
    _docx_lib = None

try:
    import openpyxl as _openpyxl_lib
except ImportError:
    _openpyxl_lib = None

try:
    import xlrd as _xlrd_lib
except ImportError:
    _xlrd_lib = None

try:
    from pptx import Presentation as _Presentation
except ImportError:
    _Presentation = None

try:
    import fitz as _fitz_lib
except ImportError:
    _fitz_lib = None

try:
    import pytesseract as _tesseract_lib
    from PIL import Image as _PIL_Image
except ImportError:
    _tesseract_lib = None
    _PIL_Image     = None


# ── Text cleaning ─────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = RE_HYPH_BREAK.sub(r"\1\2", text)
    text = RE_MULTI_SPACE.sub(" ", text)
    text = RE_NOISE_LINE.sub("", text)
    text = RE_MULTI_NL.sub("\n\n", text)
    return text.strip()


# ── PDF ───────────────────────────────────────────────────────────────────────
def _load_pdf(tmp_path: str, filename: str) -> list[Document]:
    loader    = PyPDFLoader(tmp_path)
    raw_pages = loader.load()
    if not raw_pages:
        return []

    ts       = datetime.now().isoformat()
    result   = []
    ocr_idxs = []

    for p in raw_pages:
        p.page_content = clean_text(p.page_content)
        p.metadata.update({"source_filename": filename, "file_type": "PDF", "uploaded_at": ts})
        page_idx = int(p.metadata.get("page", len(result)))
        if len(p.page_content) >= OCR_MIN_CHARS_PER_PAGE:
            result.append(p)
        else:
            ocr_idxs.append(page_idx)

    if ocr_idxs:
        total = len(raw_pages)
        kind  = "Scanned" if len(ocr_idxs) == total else "Mixed"
        logger.info(f"{kind} PDF: {len(ocr_idxs)}/{total} pages need OCR → '{filename}'")
        ocr_pages = _ocr_pdf_pages(tmp_path, filename, ocr_idxs, ts)
        result.extend(ocr_pages)
        result.sort(key=lambda d: int(d.metadata.get("page", 0)))

    return result


def _ocr_pdf_pages(
    tmp_path: str,
    filename: str,
    page_indices: list[int],
    uploaded_at: str,
) -> list[Document]:
    if _fitz_lib is None:
        raise ValueError("PyMuPDF is not installed. Run: pip install pymupdf")
    if _tesseract_lib is None or _PIL_Image is None:
        raise ValueError("pytesseract / Pillow not installed. Run: pip install pytesseract Pillow")

    if platform.system() == "Windows":
        _win_candidates = [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            os.path.expanduser(r"~\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"),
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        ]
        for _candidate in _win_candidates:
            if os.path.exists(_candidate):
                _tesseract_lib.pytesseract.tesseract_cmd = _candidate
                break

    try:
        _tesseract_lib.get_tesseract_version()
    except _tesseract_lib.TesseractNotFoundError:
        raise ValueError(
            "Tesseract OCR is not installed or not on PATH. "
            "Download it from https://github.com/UB-Mannheim/tesseract/wiki "
            "and ensure the install directory is added to your system PATH."
        )

    from PIL import ImageOps, ImageFilter

    scale    = OCR_RENDER_DPI / 72
    mat      = _fitz_lib.Matrix(scale, scale)
    doc      = _fitz_lib.open(tmp_path)
    pages    = []
    _TESS_CFG = "--oem 3 --psm 6"

    try:
        for idx in page_indices:
            if idx >= len(doc):
                continue
            page = doc[idx]
            pix  = page.get_pixmap(matrix=mat, alpha=False)
            img  = _PIL_Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            pix  = None

            img = img.convert("L")
            img = ImageOps.autocontrast(img, cutoff=2)
            img = img.filter(ImageFilter.SHARPEN)

            text    = _tesseract_lib.image_to_string(img, lang="eng", config=_TESS_CFG)
            img.close()
            cleaned = clean_text(text)

            if cleaned:
                logger.info(
                    f"OCR p{idx+1}/{len(doc)} — {len(cleaned)} chars | "
                    f"preview: {cleaned[:120].replace(chr(10), ' ')!r}"
                )
                pages.append(Document(
                    page_content=cleaned,
                    metadata={
                        "source":          tmp_path,
                        "source_filename": filename,
                        "page":            idx,
                        "file_type":       "PDF",
                        "ocr":             True,
                        "uploaded_at":     uploaded_at,
                    },
                ))
            else:
                logger.warning(f"OCR p{idx+1}/{len(doc)} — no text extracted")
    finally:
        doc.close()

    if not pages:
        raise ValueError(
            "OCR found no readable text. The PDF may be too blurry, rotated, "
            "encrypted, or in an unsupported language."
        )

    logger.info(f"OCR complete: {len(pages)}/{len(page_indices)} pages with text from '{filename}'")
    return pages


# ── Word (DOCX) ───────────────────────────────────────────────────────────────
def _load_docx(tmp_path: str, filename: str) -> list[Document]:
    if _docx_lib is None:
        raise ValueError("python-docx is not installed. Run: pip install python-docx")
    doc   = _docx_lib.Document(tmp_path)
    parts = []

    for para in doc.paragraphs:
        txt = para.text.strip()
        if not txt:
            continue
        style = para.style.name.lower() if para.style else ""
        if "heading 1" in style:
            parts.append(f"# {txt}")
        elif "heading 2" in style:
            parts.append(f"## {txt}")
        elif "heading 3" in style:
            parts.append(f"### {txt}")
        else:
            parts.append(txt)

    for table in doc.tables:
        if not table.rows:
            continue
        rows_data = [[c.text.strip() for c in row.cells] for row in table.rows]
        header = rows_data[0]
        parts.append("| " + " | ".join(header) + " |")
        parts.append("| " + " | ".join(["---"] * len(header)) + " |")
        for row in rows_data[1:]:
            parts.append("| " + " | ".join(row) + " |")

    if not parts:
        return []
    content = clean_text("\n\n".join(parts))
    logger.info(f"DOCX '{filename}': {len(content)} chars, {len(doc.tables)} table(s)")
    return [Document(
        page_content=content,
        metadata={
            "source": tmp_path, "source_filename": filename,
            "page": 0, "file_type": "Word",
            "uploaded_at": datetime.now().isoformat(),
        },
    )]


# ── Plain text / Markdown ─────────────────────────────────────────────────────
def _load_text(tmp_path: str, filename: str, file_type: str) -> list[Document]:
    with open(tmp_path, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()
    if not content.strip():
        return []
    return [Document(
        page_content=content,
        metadata={
            "source": tmp_path, "source_filename": filename,
            "page": 0, "file_type": file_type,
            "uploaded_at": datetime.now().isoformat(),
        },
    )]


# ── CSV ───────────────────────────────────────────────────────────────────────
def _load_csv(tmp_path: str, filename: str) -> list[Document]:
    with open(tmp_path, newline="", encoding="utf-8-sig", errors="replace") as f:
        reader = csv.DictReader(f)
        rows   = list(reader)
    if not rows:
        return []

    headers     = list(rows[0].keys())
    header_line = "Columns: " + " | ".join(headers)
    ts   = datetime.now().isoformat()
    docs = []

    for chunk_start in range(0, len(rows), CSV_ROWS_PER_DOC):
        chunk_rows = rows[chunk_start : chunk_start + CSV_ROWS_PER_DOC]
        lines = [f"File: {filename}", header_line]
        for i, row in enumerate(chunk_rows, start=chunk_start + 1):
            row_str = " | ".join(f"{k}: {v}" for k, v in row.items() if str(v).strip())
            if row_str:
                lines.append(f"Row {i}: {row_str}")
        content = "\n".join(lines)
        if content.strip():
            docs.append(Document(
                page_content=content,
                metadata={
                    "source":          tmp_path,
                    "source_filename": filename,
                    "page":            chunk_start // CSV_ROWS_PER_DOC,
                    "file_type":       "CSV",
                    "rows":            len(chunk_rows),
                    "uploaded_at":     ts,
                },
            ))

    logger.info(f"CSV '{filename}': {len(rows)} rows → {len(docs)} doc(s)")
    return docs


# ── Excel (XLSX) ──────────────────────────────────────────────────────────────
def _load_xlsx(tmp_path: str, filename: str) -> list[Document]:
    if _openpyxl_lib is None:
        raise ValueError("openpyxl is not installed. Run: pip install openpyxl")
    wb   = _openpyxl_lib.load_workbook(tmp_path, read_only=True, data_only=True)
    ts   = datetime.now().isoformat()
    docs = []

    for sheet_idx, name in enumerate(wb.sheetnames):
        ws       = wb[name]
        all_rows = [
            [str(v).strip() if v is not None else "" for v in row]
            for row in ws.iter_rows(values_only=True)
        ]
        all_rows = [r for r in all_rows if any(c for c in r)]
        if not all_rows:
            continue

        headers = all_rows[0]
        data    = all_rows[1:]

        for chunk_start in range(0, max(len(data), 1), CSV_ROWS_PER_DOC):
            chunk = data[chunk_start : chunk_start + CSV_ROWS_PER_DOC]
            lines = [f"File: {filename}, Sheet: {name}"]
            lines.append("| " + " | ".join(headers) + " |")
            lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
            for row in chunk:
                lines.append("| " + " | ".join(row) + " |")
            docs.append(Document(
                page_content="\n".join(lines),
                metadata={
                    "source":          tmp_path,
                    "source_filename": filename,
                    "page":            sheet_idx * 100 + chunk_start // CSV_ROWS_PER_DOC,
                    "sheet":           name,
                    "file_type":       "Excel",
                    "uploaded_at":     ts,
                },
            ))

    wb.close()
    logger.info(f"XLSX '{filename}': {len(wb.sheetnames)} sheet(s) → {len(docs)} doc(s)")
    return docs


# ── Excel (XLS) ───────────────────────────────────────────────────────────────
def _load_xls(tmp_path: str, filename: str) -> list[Document]:
    if _xlrd_lib is None:
        raise ValueError("xlrd is not installed. Run: pip install xlrd")
    wb   = _xlrd_lib.open_workbook(tmp_path)
    ts   = datetime.now().isoformat()
    docs = []

    for sheet_idx in range(wb.nsheets):
        ws       = wb.sheet_by_index(sheet_idx)
        all_rows = [
            [str(ws.cell_value(r, c)).strip() for c in range(ws.ncols)]
            for r in range(ws.nrows)
        ]
        all_rows = [row for row in all_rows if any(c for c in row)]
        if not all_rows:
            continue

        headers = all_rows[0]
        data    = all_rows[1:]

        for chunk_start in range(0, max(len(data), 1), CSV_ROWS_PER_DOC):
            chunk = data[chunk_start : chunk_start + CSV_ROWS_PER_DOC]
            lines = [f"File: {filename}, Sheet: {ws.name}"]
            lines.append("| " + " | ".join(headers) + " |")
            lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
            for row in chunk:
                lines.append("| " + " | ".join(row) + " |")
            docs.append(Document(
                page_content="\n".join(lines),
                metadata={
                    "source":          tmp_path,
                    "source_filename": filename,
                    "page":            sheet_idx * 100 + chunk_start // CSV_ROWS_PER_DOC,
                    "sheet":           ws.name,
                    "file_type":       "Excel",
                    "uploaded_at":     ts,
                },
            ))

    logger.info(f"XLS '{filename}': {wb.nsheets} sheet(s) → {len(docs)} doc(s)")
    return docs


# ── PowerPoint ────────────────────────────────────────────────────────────────
def _load_pptx(tmp_path: str, filename: str) -> list[Document]:
    if _Presentation is None:
        raise ValueError("python-pptx is not installed. Run: pip install python-pptx")
    prs  = _Presentation(tmp_path)
    docs = []
    for idx, slide in enumerate(prs.slides):
        texts = [shape.text.strip() for shape in slide.shapes
                 if hasattr(shape, "text") and shape.text.strip()]
        if texts:
            docs.append(Document(
                page_content="\n".join(texts),
                metadata={
                    "source": tmp_path, "source_filename": filename,
                    "page": idx, "slide": idx + 1, "file_type": "PowerPoint",
                    "uploaded_at": datetime.now().isoformat(),
                },
            ))
    return docs


# ── JSON ──────────────────────────────────────────────────────────────────────
def _load_json(tmp_path: str, filename: str) -> list[Document]:
    with open(tmp_path, "r", encoding="utf-8", errors="replace") as f:
        data = json.load(f)
    text = json.dumps(data, indent=2, ensure_ascii=False)
    return [Document(
        page_content=text,
        metadata={
            "source": tmp_path, "source_filename": filename,
            "page": 0, "file_type": "JSON",
            "uploaded_at": datetime.now().isoformat(),
        },
    )]


# ── XML ───────────────────────────────────────────────────────────────────────
def _load_xml(tmp_path: str, filename: str) -> list[Document]:
    def _extract(elem: ET.Element) -> list[str]:
        out = []
        tag = elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag
        if elem.text and elem.text.strip():
            out.append(f"{tag}: {elem.text.strip()}")
        for child in elem:
            out.extend(_extract(child))
        return out

    tree  = ET.parse(tmp_path)
    lines = _extract(tree.getroot())
    return [Document(
        page_content="\n".join(lines),
        metadata={
            "source": tmp_path, "source_filename": filename,
            "page": 0, "file_type": "XML",
            "uploaded_at": datetime.now().isoformat(),
        },
    )]


# ── Dispatcher ────────────────────────────────────────────────────────────────
def load_document(tmp_path: str, filename: str, ext: str) -> list[Document]:
    """Dispatch to the correct loader based on file extension."""
    try:
        if   ext == ".pdf":  return _load_pdf(tmp_path, filename)
        elif ext == ".docx": return _load_docx(tmp_path, filename)
        elif ext == ".doc":
            try:
                return _load_docx(tmp_path, filename)
            except Exception:
                raise ValueError(
                    "Legacy .doc format could not be parsed. "
                    "Please save as .docx and re-upload."
                )
        elif ext in (".txt", ".md"):
            return _load_text(tmp_path, filename, "Markdown" if ext == ".md" else "Text")
        elif ext == ".csv":  return _load_csv(tmp_path, filename)
        elif ext == ".xlsx": return _load_xlsx(tmp_path, filename)
        elif ext == ".xls":  return _load_xls(tmp_path, filename)
        elif ext == ".pptx": return _load_pptx(tmp_path, filename)
        elif ext == ".json": return _load_json(tmp_path, filename)
        elif ext == ".xml":  return _load_xml(tmp_path, filename)
        else:
            raise ValueError(f"No loader for extension '{ext}'")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not read file: {exc}") from exc
