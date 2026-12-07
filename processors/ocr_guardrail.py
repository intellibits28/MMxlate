"""OCR guardrail (NEW module, v3, 2026-12-03).

Canonical rule for when a page genuinely needs Tesseract OCR:

    OCR a page ONLY when ALL THREE hold:
      1. extractable text < 50 non-space characters,
      2. no usable text layer (fewer than 50 chars, or the chars present are
         mostly garbled / unreadable),
      3. image coverage > 50% of the page area.

Math pages are NOT scanned pages: a page whose text layer is sparse because
it is mostly equations (e.g. Matrix Calculus original pp.8/33/45 — a few
hundred characters, mostly math) must never be OCRed. Tesseract on a math
page produces garbage and can corrupt the translation. When OCR does run:
``tesseract -l mya+eng --psm 6`` at 300 dpi, math regions excluded (they
belong to ``processors/mathematics.py``, never to Tesseract).

On the Matrix Calculus original (33 pages, text-based LaTeX PDF) this rule
triggers 0 pages — verified by ``qa/matrix_checks.py``. The pre-existing
classifier in ``parsers/pdf.py`` used a looser rule (``< 30 chars + any
image``), which could OCR a low-text math page; it now consults
:func:`should_ocr_page` for the scanned decision (see parsers/pdf.py, page
classification loop).
"""

from __future__ import annotations

import re

__all__ = [
    "OCR_MIN_TEXT_CHARS",
    "OCR_MIN_IMAGE_COVERAGE",
    "TESSERACT_LANGS",
    "TESSERACT_PSM",
    "OCR_DPI",
    "has_usable_text_layer",
    "should_ocr_page",
    "page_ocr_signal",
]

# Triple-condition thresholds (see module docstring).
OCR_MIN_TEXT_CHARS = 50
OCR_MIN_IMAGE_COVERAGE = 0.50
TESSERACT_LANGS = "mya+eng"
TESSERACT_PSM = 6
OCR_DPI = 300


def has_usable_text_layer(nonspace_chars: int, garbled_ratio: float = 0.0) -> bool:
    """True when the page's text layer is usable without OCR.

    A page with >= 50 extractable characters has a text layer. Below that,
    the few characters present are only usable when they are not mostly
    garbled (a garbled scrap is not a text layer).
    """
    if nonspace_chars >= OCR_MIN_TEXT_CHARS:
        return True
    if nonspace_chars > 0 and garbled_ratio < 0.25:
        return True
    return False


def should_ocr_page(
    nonspace_chars: int,
    image_area_ratio: float,
    garbled_ratio: float = 0.0,
) -> bool:
    """Apply the triple condition. All three must hold.

    Parameters mirror the page-classification signals already computed in
    ``parsers/pdf.py`` (non-space character count, image-area/page-area
    ratio, garbled-character ratio).
    """
    if nonspace_chars >= OCR_MIN_TEXT_CHARS:
        return False
    if has_usable_text_layer(nonspace_chars, garbled_ratio):
        return False
    return image_area_ratio > OCR_MIN_IMAGE_COVERAGE


def page_ocr_signal(doc, page_index: int) -> dict:
    """Compute the guardrail inputs for one PyMuPDF page.

    ``doc`` is a :class:`fitz.Document`, ``page_index`` is 0-based.
    Returns the per-page signals plus the guardrail verdict, so QA can
    report exactly which pages would trigger OCR and why.
    """
    import fitz  # PyMuPDF; imported lazily so the module stays importable.

    page = doc[page_index]
    text = page.get_text("text") or ""
    nonspace_chars = len(re.sub(r"\s+", "", text))
    page_area = max(1.0, float(page.rect.width * page.rect.height))
    try:
        img_infos = page.get_image_info(xrefs=True)
    except Exception:
        img_infos = []
    img_area = 0.0
    for info in img_infos:
        b = info.get("bbox")
        if b and len(b) == 4:
            img_area += max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    image_area_ratio = min(1.0, img_area / page_area)
    return {
        "page": page_index + 1,
        "nonspace_chars": nonspace_chars,
        "image_count": len(img_infos),
        "image_area_ratio": round(image_area_ratio, 3),
        "has_text_layer": has_usable_text_layer(nonspace_chars),
        "should_ocr": should_ocr_page(nonspace_chars, image_area_ratio),
    }
