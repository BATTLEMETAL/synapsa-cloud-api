"""
document_parser.py
==================
Extracts text from invoice files (PDF, PNG, JPG, TIFF).
Ported from Synapsa app_ksiegowosc.py — pure Python, no Streamlit.

Priority:
1. PyMuPDF native text layer (fast, lossless)
2. Tesseract OCR (fallback for scanned docs / images)
"""

from __future__ import annotations

import os
from io import BytesIO


SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp", ".txt"}


def extract_text_from_bytes(file_bytes: bytes, filename: str) -> str:
    """Extract text from raw bytes. Used by FastAPI UploadFile."""
    ext = os.path.splitext(filename)[1].lower()
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        return extract_text_from_file(tmp_path)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def extract_text_from_file(path: str) -> str:
    """
    Extract text from a file path.
    Supports: PDF, PNG, JPG, JPEG, BMP, TIFF, TXT
    """
    ext = os.path.splitext(path)[1].lower()
    text = ""

    if ext in (".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"):
        # --- Pass 1: PyMuPDF native text ---
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(path)
            pages_text = [page.get_text("text") for page in doc]
            doc.close()
            text = "\n".join(pages_text).strip()
            # If PDF has real text layer and it's substantial, return directly
            if ext == ".pdf" and len(text) >= 50:
                return text
        except Exception:
            text = ""

        # --- Pass 2: Tesseract OCR fallback ---
        try:
            from PIL import Image
            import pytesseract

            if ext == ".pdf":
                import fitz
                doc = fitz.open(path)
                ocr_pages = []
                for page in doc:
                    pix = page.get_pixmap(dpi=150)
                    img = Image.open(BytesIO(pix.tobytes("png")))
                    ocr_pages.append(pytesseract.image_to_string(img, lang="pol+eng"))
                doc.close()
                text = "\n".join(ocr_pages).strip()
            else:
                img = Image.open(path)
                text = pytesseract.image_to_string(img, lang="pol+eng").strip()
        except Exception:
            pass

    elif ext in (".txt", ".csv"):
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
        except Exception:
            pass

    return text
