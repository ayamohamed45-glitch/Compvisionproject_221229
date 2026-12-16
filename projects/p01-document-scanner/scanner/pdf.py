"""Saving scanned pages as a (optionally searchable) multi-page PDF."""

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def _to_pil(page: np.ndarray) -> Image.Image:
    if page.ndim == 2:
        return Image.fromarray(page)
    return Image.fromarray(cv2.cvtColor(page, cv2.COLOR_BGR2RGB))


def tesseract_available() -> bool:
    try:
        import pytesseract
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def save_pdf(pages: list[np.ndarray], path: str | Path, dpi: int = 200,
             ocr_lang: str | None = None) -> Path:
    """Write pages to one PDF.

    ocr_lang: e.g. "eng", "ara" or "eng+ara". When given, Tesseract adds an
    invisible text layer under each page image, so the PDF can be searched
    and copied from. Requires the tesseract program to be installed.
    """
    if not pages:
        raise ValueError("no pages to save")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    images = [_to_pil(p) for p in pages]

    if ocr_lang is None:
        images[0].save(path, "PDF", resolution=dpi, save_all=True, append_images=images[1:])
        return path

    if not tesseract_available():
        raise RuntimeError(
            "searchable PDF needs Tesseract OCR: install it (e.g. "
            "`sudo apt install tesseract-ocr tesseract-ocr-ara`) or omit --ocr")
    import pytesseract
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter()
    for image in images:
        page_pdf = pytesseract.image_to_pdf_or_hocr(
            image, extension="pdf", lang=ocr_lang, config=f"--dpi {dpi}")
        writer.append(PdfReader(io.BytesIO(page_pdf)))
    with open(path, "wb") as handle:
        writer.write(handle)
    return path
