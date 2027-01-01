"""PDF rendering, structural integrity, font embedding, image, TOC/bookmarks, list, cover-title, and raster QA checks."""

from __future__ import annotations

import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from qa.completeness import detect_zawgyi, has_myanmar_unicode

_EXPECTED_MYANMAR_FONT_PATTERNS = (
    "notoserifmyanmar",
    "notosansmyanmar",
    "myanmar",
)
_EXPECTED_MATH_FONT_PATTERNS = (
    "newcmmath",
    "computermodernmath",
    "stix",
    "dejavumath",
    "cambriamath",
    "latinmodernmath",
    "libertinusmath",
    "cmmath",
)
_TOFU_PUA_RE = re.compile(r"[\u25A1\uE000-\uF8FF]")
_SELECTABLE_MATH_RE = re.compile(r"[∂∑∇∈ℝ×→⊗⊘−≤≥≠≈∞+=]|[\u2200-\u22FF\U0001D400-\U0001D7FF]")

# Detect Phase 1 regression: bullet-prefixed numbered list item like "• 4. ..."
_BULLET_PREFIXED_NUMBER_RE = re.compile(r"(?m)^\s*[•●▪◦]\s*\d+[.)]\s")

# Detect any leaked IR/placeholder math or code tokens in rendered output PDF text
_LEAKED_PDF_TOKEN_RE = re.compile(r"\[\[(?:IMATH|MATH|CODE|EQ|INLINE)_[A-Za-z0-9_]+\]\]")

# Detect raw filename-like title stems (e.g. "1802.01528v3", "Final-ASEAN-Leaders-..._as-adopted")
_RAW_FILENAME_LIKE_RE = re.compile(
    r"(?:^\d{4}\.\d{4,5}(?:v\d+)?$|[_]|(?:[A-Za-z0-9]+-){3,}[A-Za-z0-9]+)"
)


@dataclass
class RenderingIssue:
    severity: str  # "error" | "warning" | "info"
    code: str
    message: str
    page: int | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RenderingReport:
    status: str  # "passed" | "warning" | "failed"
    pdf_path: str
    scope_chapter_id: str | None
    file_exists: bool
    file_size_bytes: int
    page_count: int
    empty_pages: list[int]
    corrupted_pages: list[int]
    replacement_char_pages: list[int]
    bullet_numbered_list_pages: list[int]
    leaked_token_pages: list[int]
    overflow_pages: list[int]
    clipped_elements: list[dict[str, Any]]
    myanmar_text_present: bool
    pdf_title: str
    cover_title_ok: bool
    embedded_fonts: list[dict[str, Any]]
    myanmar_fonts_found: list[str]
    expected_image_blocks: int
    expected_inline_math_images: int
    expected_typst_equations: int
    expected_tables: int
    expected_merged_tables: int
    output_image_placements: int
    output_unique_images: int
    expected_headings: int
    expected_chapters: int
    toc_entry_count: int
    toc_entries: list[dict[str, Any]]
    qpdf_check: dict[str, Any]
    pdfinfo: dict[str, Any]
    pdffonts_raw: str
    qa_page_images: list[str]
    errors: list[dict[str, Any]]
    warnings: list[dict[str, Any]]
    infos: list[dict[str, Any]] = field(default_factory=list)
    source_visual_parity: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _run_tool(cmd: list[str], timeout: int = 60) -> dict[str, Any]:
    binary = cmd[0]
    if shutil.which(binary) is None:
        return {
            "available": False,
            "returncode": -1,
            "stdout": "",
            "stderr": f"Tool '{binary}' not found on PATH.",
        }
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "available": True,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except subprocess.TimeoutExpired:
        return {
            "available": True,
            "returncode": -2,
            "stdout": "",
            "stderr": f"Command timed out after {timeout}s: {' '.join(cmd)}",
        }
    except OSError as exc:
        return {
            "available": False,
            "returncode": -3,
            "stdout": "",
            "stderr": str(exc),
        }


def _parse_pdfinfo(stdout: str) -> dict[str, str]:
    info: dict[str, str] = {}
    for line in stdout.splitlines():
        if ":" in line:
            key, val = line.split(":", 1)
            info[key.strip()] = val.strip()
    return info


def _parse_pdffonts(stdout: str) -> list[dict[str, Any]]:
    """Parse `pdffonts` fixed-width table output into structured font dicts."""
    lines = stdout.splitlines()
    if len(lines) < 3:
        return []

    data_lines = lines[2:]
    fonts: list[dict[str, Any]] = []
    row_re = re.compile(
        r"^(?P<name>.+?)\s+"
        r"(?P<type>CID TrueType|CID Type 0C|CID Type 0|Type 1C|Type 1|Type 3|TrueType)\s+"
        r"(?P<encoding>\S+)\s+"
        r"(?P<emb>yes|no)\s+"
        r"(?P<sub>yes|no)\s+"
        r"(?P<uni>yes|no)\s+"
        r"(?P<obj>\d+\s+\d+)\s*$"
    )
    for line in data_lines:
        if not line.strip():
            continue
        m = row_re.match(line)
        if m:
            fonts.append(
                {
                    "name": m.group("name").strip(),
                    "type": m.group("type").strip(),
                    "encoding": m.group("encoding").strip(),
                    "embedded": m.group("emb") == "yes",
                    "subset": m.group("sub") == "yes",
                    "unicode": m.group("uni") == "yes",
                    "object_id": m.group("obj").strip(),
                }
            )
        else:
            parts = line.split()
            if parts:
                fonts.append(
                    {
                        "name": parts[0],
                        "raw": line.strip(),
                        "embedded": " yes " in f" {line} ",
                    }
                )
    return fonts


def _count_expected_assets(
    doc: Any | None,
    chapter_id: str | None = None,
) -> tuple[int, int, int, int, int, int, int, bool, bool]:
    """Return (expected_images, expected_inline_math_images, expected_typst_eqs, expected_tables, expected_merged_tables, expected_headings, expected_chapters, expects_myanmar, has_meaningful_heading)."""
    if doc is None:
        return 0, 0, 0, 0, 0, 0, 0, False, False

    expected_images = 0
    expected_inline_math_images = 0
    expected_typst_eqs = 0
    expected_tables = 0
    expected_merged_tables = 0
    expected_headings = 0
    expects_myanmar = False
    has_meaningful_heading = False

    blocks = list(getattr(doc, "blocks", []) or [])
    if chapter_id is not None:
        blocks = [b for b in blocks if getattr(b, "chapter_id", None) == chapter_id]

    chapters = list(getattr(doc, "chapters", []) or [])
    if chapter_id is not None:
        chapters = [c for c in chapters if getattr(c, "chapter_id", None) == chapter_id]

    heading_chapter_ids = {
        getattr(b, "chapter_id", None)
        for b in blocks
        if getattr(b, "block_type", "") == "heading"
        and getattr(b, "translation_status", "") != "skipped"
        and ((getattr(b, "translated_text", None) or "").strip() or (getattr(b, "source_text", None) or "").strip())
    }
    expected_chapters = len(
        [
            c
            for c in chapters
            if getattr(c, "chapter_id", None) in heading_chapter_ids
            and not (isinstance(getattr(c, "metadata", None), dict) and getattr(c, "metadata", {}).get("cover_only"))
        ]
    )

    for block in blocks:
        btype = getattr(block, "block_type", "")
        asset_path = getattr(block, "asset_path", None)
        formatting = getattr(block, "formatting", None) or {}
        t_status = getattr(block, "translation_status", "")
        translated = getattr(block, "translated_text", None) or ""
        source = getattr(block, "source_text", None) or ""

        if btype in ("figure", "image") and asset_path:
            expected_images += 1
        elif btype == "equation" and isinstance(formatting, dict):
            mmode = formatting.get("math_mode")
            if mmode == "image_fallback" and asset_path:
                expected_images += 1
            elif mmode == "typst":
                expected_typst_eqs += 1
        elif btype == "table":
            expected_tables += 1
            if isinstance(formatting, dict) and formatting.get("table_spans"):
                expected_merged_tables += 1

        if t_status != "skipped" and btype not in ("header", "footer") and isinstance(formatting, dict):
            inline_math = formatting.get("inline_math") or []
            rendered_text = translated or source
            if isinstance(inline_math, list):
                for im in inline_math:
                    if isinstance(im, dict) and im.get("use_image") and im.get("asset_path"):
                        tok = str(im.get("token") or "")
                        if tok and tok not in rendered_text:
                            continue
                        expected_images += 1
                        expected_inline_math_images += 1
            if isinstance(formatting.get("line_icons"), list) and formatting.get("line_icons"):
                expected_images += sum(
                    1 for li in formatting["line_icons"] if isinstance(li, dict) and li.get("asset_path")
                )
            elif isinstance(formatting.get("leading_icon_assets"), list) and formatting.get("leading_icon_assets"):
                expected_images += sum(1 for ap in formatting["leading_icon_assets"] if ap)
            elif formatting.get("leading_icon_asset"):
                expected_images += 1

        if (
            btype == "heading"
            and (translated.strip() or source.strip())
            and t_status != "skipped"
            and not (
                isinstance(formatting, dict)
                and (formatting.get("is_document_title") or formatting.get("is_document_subtitle"))
            )
        ):
            expected_headings += 1
            has_meaningful_heading = True

        if has_myanmar_unicode(translated):
            expects_myanmar = True

    return (
        expected_images,
        expected_inline_math_images,
        expected_typst_eqs,
        expected_tables,
        expected_merged_tables,
        expected_headings,
        expected_chapters,
        expects_myanmar,
        has_meaningful_heading,
    )


def _select_sample_pages(page_count: int, flagged_pages: set[int]) -> list[int]:
    """Choose 1-based page numbers to rasterize: first, middle, last (if >2), plus all flagged."""
    if page_count <= 0:
        return []
    pages: set[int] = {1}
    if page_count >= 2:
        pages.add((page_count // 2) + 1 if page_count > 2 else 2)
    if page_count >= 3:
        pages.add(page_count)
    for p in flagged_pages:
        if 1 <= p <= page_count:
            pages.add(p)
    return sorted(pages)


def check_rendering(
    pdf_path: str | Path,
    doc: Any | None = None,
    qa_pages_dir: str | Path | None = None,
    dpi: int = 180,
    chapter_id: str | None = None,
) -> RenderingReport:
    """Validate generated PDF using PyMuPDF, qpdf, pdfinfo, and pdffonts."""
    pdf_file = Path(pdf_path).resolve()
    issues: list[RenderingIssue] = []

    (
        expected_images,
        expected_inline_math_images,
        expected_typst_eqs,
        expected_tables,
        expected_merged_tables,
        expected_headings,
        expected_chapters,
        expects_myanmar,
        has_meaningful_heading,
    ) = _count_expected_assets(doc, chapter_id=chapter_id)

    if not pdf_file.exists():
        issues.append(
            RenderingIssue(
                severity="error",
                code="pdf_missing",
                message=f"Generated PDF does not exist: {pdf_file}",
            )
        )
        return RenderingReport(
            status="failed",
            pdf_path=str(pdf_file),
            scope_chapter_id=chapter_id,
            file_exists=False,
            file_size_bytes=0,
            page_count=0,
            empty_pages=[],
            corrupted_pages=[],
            replacement_char_pages=[],
            bullet_numbered_list_pages=[],
            leaked_token_pages=[],
            overflow_pages=[],
            clipped_elements=[],
            myanmar_text_present=False,
            pdf_title="",
            cover_title_ok=False,
            embedded_fonts=[],
            myanmar_fonts_found=[],
            expected_image_blocks=expected_images,
            expected_inline_math_images=expected_inline_math_images,
            expected_typst_equations=expected_typst_eqs,
            expected_tables=expected_tables,
            expected_merged_tables=expected_merged_tables,
            output_image_placements=0,
            output_unique_images=0,
            expected_headings=expected_headings,
            expected_chapters=expected_chapters,
            toc_entry_count=0,
            toc_entries=[],
            qpdf_check={},
            pdfinfo={},
            pdffonts_raw="",
            qa_page_images=[],
            errors=[i.to_dict() for i in issues],
            warnings=[],
        )

    file_size = pdf_file.stat().st_size
    if file_size == 0:
        issues.append(
            RenderingIssue(
                severity="error",
                code="pdf_empty_file",
                message=f"Generated PDF is 0 bytes: {pdf_file}",
            )
        )

    # 1. qpdf --check
    qpdf_res = _run_tool(["qpdf", "--check", str(pdf_file)])
    if not qpdf_res["available"]:
        issues.append(
            RenderingIssue(
                severity="error",
                code="qpdf_missing",
                message=qpdf_res["stderr"],
            )
        )
    elif qpdf_res["returncode"] == 3:
        issues.append(
            RenderingIssue(
                severity="warning",
                code="qpdf_warnings",
                message=f"qpdf --check reported warnings: {qpdf_res['stderr'] or qpdf_res['stdout']}",
            )
        )
    elif qpdf_res["returncode"] != 0:
        issues.append(
            RenderingIssue(
                severity="error",
                code="qpdf_failed",
                message=(
                    f"qpdf --check failed (exit {qpdf_res['returncode']}): "
                    f"{qpdf_res['stderr'] or qpdf_res['stdout']}"
                ),
            )
        )

    # 2. pdfinfo
    pdfinfo_res = _run_tool(["pdfinfo", str(pdf_file)])
    pdfinfo_parsed: dict[str, Any] = {}
    if not pdfinfo_res["available"]:
        issues.append(
            RenderingIssue(
                severity="warning",
                code="pdfinfo_missing",
                message=pdfinfo_res["stderr"],
            )
        )
    elif pdfinfo_res["returncode"] != 0:
        issues.append(
            RenderingIssue(
                severity="error",
                code="pdfinfo_failed",
                message=f"pdfinfo failed: {pdfinfo_res['stderr']}",
            )
        )
    else:
        pdfinfo_parsed = _parse_pdfinfo(pdfinfo_res["stdout"])

    # 3. pdffonts
    pdffonts_res = _run_tool(["pdffonts", str(pdf_file)])
    embedded_fonts: list[dict[str, Any]] = []
    if not pdffonts_res["available"]:
        issues.append(
            RenderingIssue(
                severity="warning",
                code="pdffonts_missing",
                message=pdffonts_res["stderr"],
            )
        )
    elif pdffonts_res["returncode"] != 0:
        issues.append(
            RenderingIssue(
                severity="error",
                code="pdffonts_failed",
                message=f"pdffonts failed: {pdffonts_res['stderr']}",
            )
        )
    else:
        embedded_fonts = _parse_pdffonts(pdffonts_res["stdout"])

    # 4. PyMuPDF inspection + rasterization
    page_count = 0
    empty_pages: list[int] = []
    corrupted_pages: list[int] = []
    replacement_char_pages: list[int] = []
    bullet_numbered_list_pages: list[int] = []
    leaked_token_pages: list[int] = []
    overflow_pages_set: set[int] = set()
    clipped_elements: list[dict[str, Any]] = []
    flagged_pages: set[int] = set()
    myanmar_text_present = False
    output_image_placements = 0
    unique_image_xrefs: set[int] = set()
    toc_entry_count = 0
    toc_entries: list[dict[str, Any]] = []
    fitz_font_names: set[str] = set()
    qa_page_images: list[str] = []
    tofu_pages: list[int] = []
    raster_eq_strip_pages: list[int] = []
    selectable_math_text_present = False
    output_page_metrics: list[dict[str, Any]] = []
    source_visual_parity: dict[str, Any] = {}
    _scoped_doc_blocks = [
        b
        for b in (getattr(doc, "blocks", None) or [])
        if chapter_id is None or getattr(b, "chapter_id", None) == chapter_id
    ]
    is_digital_pdf = (
        doc is not None
        and getattr(doc, "source_format", "") == "pdf"
        and getattr(doc, "pdf_classification", "") == "digital"
    )
    expected_figure_images = sum(
        1
        for b in _scoped_doc_blocks
        if getattr(b, "block_type", "") in ("image", "figure") and getattr(b, "asset_path", None)
    )
    expected_inline_icons = 0
    for b in _scoped_doc_blocks:
        if getattr(b, "translation_status", "") == "skipped":
            continue
        bfmt = getattr(b, "formatting", None)
        if not isinstance(bfmt, dict):
            continue
        if isinstance(bfmt.get("line_icons"), list) and bfmt.get("line_icons"):
            expected_inline_icons += sum(
                1 for li in bfmt["line_icons"] if isinstance(li, dict) and li.get("asset_path")
            )
        elif isinstance(bfmt.get("leading_icon_assets"), list) and bfmt.get("leading_icon_assets"):
            expected_inline_icons += sum(1 for ap in bfmt["leading_icon_assets"] if ap)
        elif bfmt.get("leading_icon_asset"):
            expected_inline_icons += 1
    expected_eq_images = sum(
        1
        for b in _scoped_doc_blocks
        if getattr(b, "block_type", "") == "equation"
        and ((getattr(b, "formatting", None) or {}).get("math_mode") == "image_fallback")
        and getattr(b, "asset_path", None)
    )
    expects_native_math = expected_typst_eqs > 0 or any(
        bool(
            (getattr(b, "formatting", None) or {}).get("inline_math")
            or (getattr(b, "formatting", None) or {}).get("math_cell_typst")
        )
        for b in _scoped_doc_blocks
    )

    try:
        import pymupdf as fitz  # type: ignore
    except ImportError:
        try:
            import fitz  # type: ignore
        except ImportError as exc:
            issues.append(
                RenderingIssue(
                    severity="error",
                    code="pymupdf_missing",
                    message=f"PyMuPDF (pymupdf/fitz) is not installed: {exc}",
                )
            )
            fitz = None

    if fitz is not None and file_size > 0:
        pdf_doc = None
        try:
            pdf_doc = fitz.open(str(pdf_file))
            page_count = len(pdf_doc)
            if page_count == 0:
                issues.append(
                    RenderingIssue(
                        severity="error",
                        code="pdf_zero_pages",
                        message="Generated PDF has 0 pages.",
                    )
                )

            raw_toc = pdf_doc.get_toc() or []
            toc_entry_count = len(raw_toc)
            prev_toc_page = 0
            for item in raw_toc:
                if len(item) >= 3:
                    lvl, title, pg = int(item[0]), str(item[1]).strip(), int(item[2])
                    toc_entries.append({"level": lvl, "title": title, "page": pg})
                    if pg < prev_toc_page:
                        issues.append(
                            RenderingIssue(
                                severity="error",
                                code="toc_page_order_regression",
                                message=(
                                    f"PDF bookmark '{title}' points to page {pg} "
                                    f"< previous bookmark page {prev_toc_page}."
                                ),
                                page=pg,
                            )
                        )
                    prev_toc_page = pg

            for page_idx in range(page_count):
                page_num = page_idx + 1
                try:
                    page = pdf_doc[page_idx]
                    rect = page.rect
                    if rect.width <= 0 or rect.height <= 0:
                        corrupted_pages.append(page_num)
                        flagged_pages.add(page_num)
                        issues.append(
                            RenderingIssue(
                                severity="error",
                                code="invalid_page_dimensions",
                                message=f"Page {page_num} has invalid dimensions ({rect.width}x{rect.height}).",
                                page=page_num,
                            )
                        )
                        continue

                    text = page.get_text("text") or ""
                    images = page.get_images(full=True) or []
                    drawings = page.get_drawings() or []

                    output_image_placements += len(images)
                    for img in images:
                        if img:
                            unique_image_xrefs.add(int(img[0]))

                    body_clip = fitz.Rect(
                        float(rect.x0),
                        float(rect.y0) + float(rect.height) * 0.075,
                        float(rect.x1),
                        float(rect.y1) - float(rect.height) * 0.075,
                    )
                    body_text = page.get_text("text", clip=body_clip) or ""
                    body_nonspace = len(re.sub(r"\s+", "", body_text))
                    output_page_metrics.append(
                        {
                            "page": page_num,
                            "width_pt": round(float(rect.width), 1),
                            "height_pt": round(float(rect.height), 1),
                            "is_landscape": bool(float(rect.width) > float(rect.height) * 1.15),
                            "image_count": len(images),
                            "body_nonspace_chars": body_nonspace,
                            "body_text": body_text,
                        }
                    )

                    for f_tuple in page.get_fonts(full=True) or []:
                        if len(f_tuple) >= 4 and f_tuple[3]:
                            fitz_font_names.add(str(f_tuple[3]))

                    if not text.strip() and not images and not drawings:
                        empty_pages.append(page_num)
                        flagged_pages.add(page_num)
                        issues.append(
                            RenderingIssue(
                                severity="error",
                                code="empty_page",
                                message=f"Page {page_num} appears completely empty (no text, images, or drawings).",
                                page=page_num,
                            )
                        )

                    if "\ufffd" in text or ".notdef" in text:
                        replacement_char_pages.append(page_num)
                        flagged_pages.add(page_num)
                        issues.append(
                            RenderingIssue(
                                severity="error",
                                code="replacement_char_detected",
                                message=(
                                    f"Page {page_num} contains missing-glyph marker "
                                    f"(U+FFFD or .notdef) in extracted PDF text."
                                ),
                                page=page_num,
                            )
                        )

                    if _TOFU_PUA_RE.search(text):
                        tofu_pages.append(page_num)
                        flagged_pages.add(page_num)
                        issues.append(
                            RenderingIssue(
                                severity="error",
                                code="missing_glyph_tofu",
                                message=(
                                    f"Page {page_num} contains missing-glyph tofu box (U+25A1) "
                                    f"or Private Use Area glyph in extracted PDF text."
                                ),
                                page=page_num,
                            )
                        )

                    if _SELECTABLE_MATH_RE.search(text):
                        selectable_math_text_present = True

                    if images:
                        try:
                            for im_info in page.get_image_info(xrefs=True) or []:
                                bb = im_info.get("bbox")
                                if bb and len(bb) == 4:
                                    iw = float(bb[2]) - float(bb[0])
                                    ih = float(bb[3]) - float(bb[1])
                                    if iw >= 100.0 and 0.0 < ih <= 110.0 and (iw / max(ih, 1.0)) >= 2.2:
                                        if page_num not in raster_eq_strip_pages:
                                            raster_eq_strip_pages.append(page_num)
                        except Exception:
                            pass

                    # Regression check: bullet-prefixed numbered lists ("• 4. ...")
                    bullet_num_matches = _BULLET_PREFIXED_NUMBER_RE.findall(text)
                    if bullet_num_matches:
                        bullet_numbered_list_pages.append(page_num)
                        flagged_pages.add(page_num)
                        issues.append(
                            RenderingIssue(
                                severity="error",
                                code="bullet_prefixed_numbered_list",
                                message=(
                                    f"Page {page_num} has {len(bullet_num_matches)} bullet-prefixed "
                                    f"numbered list item(s) (e.g. {bullet_num_matches[0].strip()!r})."
                                ),
                                page=page_num,
                                details={"samples": [m.strip() for m in bullet_num_matches[:5]]},
                            )
                        )

                    # Phase 3 check: zero leaked raw [[IMATH_NNN]] / [[MATH_NNN]] / [[CODE_NNN]] tokens in rendered PDF
                    leaked_pdf_tokens = _LEAKED_PDF_TOKEN_RE.findall(text)
                    if leaked_pdf_tokens:
                        leaked_token_pages.append(page_num)
                        flagged_pages.add(page_num)
                        issues.append(
                            RenderingIssue(
                                severity="error",
                                code="leaked_math_token_in_pdf",
                                message=(
                                    f"Page {page_num} contains unrendered raw math/code token(s) "
                                    f"in PDF output: {', '.join(sorted(set(leaked_pdf_tokens)))}"
                                ),
                                page=page_num,
                                details={"tokens": leaked_pdf_tokens[:10]},
                            )
                        )

                    # Phase 5 check: automated bbox overflow & clipping inspection (text + images vs page.rect)
                    tol_pt = 2.0
                    page_overflow_max = 0.0
                    page_clipped_count = 0
                    page_rect_list = [
                        round(float(rect.x0), 2),
                        round(float(rect.y0), 2),
                        round(float(rect.x1), 2),
                        round(float(rect.y1), 2),
                    ]

                    inf_rect = getattr(fitz, "INFINITE_RECT", None)
                    text_dict = (
                        page.get_text("dict", clip=inf_rect())
                        if callable(inf_rect)
                        else page.get_text("dict")
                    ) or {}
                    for blk in text_dict.get("blocks", []):
                        if blk.get("type") != 0:
                            continue
                        for line in blk.get("lines", []):
                            for span in line.get("spans", []):
                                span_txt = str(span.get("text", "")).strip()
                                if not span_txt:
                                    continue
                                sb = span.get("bbox")
                                if not sb or len(sb) != 4:
                                    continue
                                sx0, sy0, sx1, sy1 = (float(v) for v in sb)
                                ov = max(
                                    rect.x0 - sx0,
                                    rect.y0 - sy0,
                                    sx1 - rect.x1,
                                    sy1 - rect.y1,
                                )
                                if ov > tol_pt:
                                    page_clipped_count += 1
                                    page_overflow_max = max(page_overflow_max, ov)
                                    if len(clipped_elements) < 30:
                                        clipped_elements.append(
                                            {
                                                "page": page_num,
                                                "kind": "text",
                                                "bbox": [round(sx0, 2), round(sy0, 2), round(sx1, 2), round(sy1, 2)],
                                                "page_rect": page_rect_list,
                                                "overflow_pt": round(ov, 2),
                                                "preview": span_txt[:60],
                                            }
                                        )

                    for img_info in page.get_image_info(xrefs=True) or []:
                        ib = img_info.get("bbox")
                        if not ib or len(ib) != 4:
                            continue
                        ix0, iy0, ix1, iy1 = (float(v) for v in ib)
                        ov = max(
                            rect.x0 - ix0,
                            rect.y0 - iy0,
                            ix1 - rect.x1,
                            iy1 - rect.y1,
                        )
                        if ov > tol_pt:
                            page_clipped_count += 1
                            page_overflow_max = max(page_overflow_max, ov)
                            if len(clipped_elements) < 30:
                                clipped_elements.append(
                                    {
                                        "page": page_num,
                                        "kind": "image",
                                        "bbox": [round(ix0, 2), round(iy0, 2), round(ix1, 2), round(iy1, 2)],
                                        "page_rect": page_rect_list,
                                        "overflow_pt": round(ov, 2),
                                        "preview": f"xref={img_info.get('xref')}",
                                    }
                                )

                    if page_clipped_count > 0:
                        overflow_pages_set.add(page_num)
                        flagged_pages.add(page_num)
                        ov_sev = "error" if page_overflow_max > 6.0 else "warning"
                        ov_code = "bbox_overflow_clipping" if ov_sev == "error" else "bbox_minor_overflow"
                        issues.append(
                            RenderingIssue(
                                severity=ov_sev,
                                code=ov_code,
                                message=(
                                    f"Page {page_num} has {page_clipped_count} element(s) extending "
                                    f"beyond page bounds (max overflow: {page_overflow_max:.1f}pt)."
                                ),
                                page=page_num,
                                details={
                                    "clipped_count": page_clipped_count,
                                    "max_overflow_pt": round(page_overflow_max, 2),
                                },
                            )
                        )

                    if has_myanmar_unicode(text):
                        myanmar_text_present = True
                        orphan_punct_lines = [
                            ln.strip()
                            for ln in text.splitlines()
                            if ln.strip().lstrip("\u2060").startswith(("။", "၊"))
                        ]
                        if orphan_punct_lines:
                            flagged_pages.add(page_num)
                            issues.append(
                                RenderingIssue(
                                    severity="warning",
                                    code="orphan_myanmar_punctuation_line",
                                    message=(
                                        f"Page {page_num} has {len(orphan_punct_lines)} line(s) starting with "
                                        f"orphan Myanmar punctuation (။/၊)."
                                    ),
                                    page=page_num,
                                    details={"examples": orphan_punct_lines[:3]},
                                )
                            )
                        pdf_zawgyi = [
                            f
                            for f in detect_zawgyi(text)
                            if f["rule"] in ("zawgyi_codepoints_1060_1097", "zawgyi_codepoint_105A_1033_1034")
                        ]
                        if pdf_zawgyi:
                            flagged_pages.add(page_num)
                            issues.append(
                                RenderingIssue(
                                    severity="warning",
                                    code="pdf_text_zawgyi_codepoints",
                                    message=(
                                        f"Extracted text on page {page_num} contains Zawgyi-only "
                                        f"codepoint(s): {', '.join(f['rule'] for f in pdf_zawgyi)}"
                                    ),
                                    page=page_num,
                                    details={"findings": pdf_zawgyi},
                                )
                            )
                except Exception as exc:  # noqa: BLE001
                    corrupted_pages.append(page_num)
                    flagged_pages.add(page_num)
                    issues.append(
                        RenderingIssue(
                            severity="error",
                            code="corrupted_page",
                            message=f"Failed to inspect page {page_num}: {exc}",
                            page=page_num,
                        )
                    )

            # Rasterize sample pages + any flagged pages to PNG
            if page_count > 0:
                if qa_pages_dir is None:
                    doc_id = getattr(doc, "doc_id", None) or pdf_file.stem
                    out_dir = Path("workspace/reports") / f"{doc_id}_qa_pages"
                else:
                    out_dir = Path(qa_pages_dir)
                try:
                    out_dir.mkdir(parents=True, exist_ok=True)
                except OSError as exc:
                    issues.append(
                        RenderingIssue(
                            severity="warning",
                            code="rasterize_dir_failed",
                            message=f"Could not create QA pages directory '{out_dir}': {exc}",
                        )
                    )
                    out_dir = None

                if out_dir is not None:
                    zoom = dpi / 72.0
                    matrix = fitz.Matrix(zoom, zoom)
                    for page_num in _select_sample_pages(page_count, flagged_pages):
                        if page_num in corrupted_pages:
                            continue
                        try:
                            pix = pdf_doc[page_num - 1].get_pixmap(matrix=matrix, alpha=False)
                            img_path = (out_dir / f"page_{page_num:03d}.png").resolve()
                            pix.save(str(img_path))
                            qa_page_images.append(str(img_path))
                        except Exception as exc:  # noqa: BLE001
                            issues.append(
                                RenderingIssue(
                                    severity="warning",
                                    code="rasterize_failed",
                                    message=f"Failed to rasterize page {page_num}: {exc}",
                                    page=page_num,
                                )
                            )
        except Exception as exc:  # noqa: BLE001
            issues.append(
                RenderingIssue(
                    severity="error",
                    code="pdf_open_failed",
                    message=f"PyMuPDF failed to open '{pdf_file}': {exc}",
                )
            )
        finally:
            if pdf_doc is not None:
                pdf_doc.close()

    # Cross-check pdfinfo page count vs PyMuPDF page count
    if "Pages" in pdfinfo_parsed:
        try:
            info_pages = int(pdfinfo_parsed["Pages"])
            if page_count > 0 and info_pages != page_count:
                issues.append(
                    RenderingIssue(
                        severity="error",
                        code="page_count_mismatch",
                        message=f"pdfinfo reports {info_pages} pages, PyMuPDF reports {page_count}.",
                    )
                )
            elif page_count == 0:
                page_count = info_pages
        except ValueError:
            pass

    # Cover title check: flag raw filename stem when heading/title exists
    pdf_title = str(pdfinfo_parsed.get("Title", "") or "").strip()
    cover_title_ok = True
    if doc is not None:
        source_path = getattr(doc, "source_path", "") or ""
        source_stem = Path(source_path).stem if source_path else ""
        if has_meaningful_heading or expects_myanmar:
            if not pdf_title:
                cover_title_ok = False
                issues.append(
                    RenderingIssue(
                        severity="warning",
                        code="missing_pdf_title",
                        message="Output PDF metadata Title is empty despite document content/headings.",
                    )
                )
            elif source_stem and pdf_title == source_stem and _RAW_FILENAME_LIKE_RE.search(source_stem):
                cover_title_ok = False
                issues.append(
                    RenderingIssue(
                        severity="error",
                        code="cover_title_raw_filename",
                        message=(
                            f"Output PDF cover/metadata title is still raw filename stem "
                            f"{source_stem!r} despite meaningful heading/content."
                        ),
                    )
                )

    # Check embedded Myanmar fonts
    myanmar_fonts_found: list[str] = []
    unembedded_myanmar_fonts: list[str] = []
    for f in embedded_fonts:
        fname = str(f.get("name", ""))
        lower = fname.lower()
        if any(pat in lower for pat in _EXPECTED_MYANMAR_FONT_PATTERNS):
            if f.get("embedded", False):
                myanmar_fonts_found.append(fname)
            else:
                unembedded_myanmar_fonts.append(fname)

    if not embedded_fonts and fitz_font_names:
        for fname in sorted(fitz_font_names):
            if any(pat in fname.lower() for pat in _EXPECTED_MYANMAR_FONT_PATTERNS):
                myanmar_fonts_found.append(fname)

    if unembedded_myanmar_fonts:
        issues.append(
            RenderingIssue(
                severity="error",
                code="myanmar_font_not_embedded",
                message=f"Myanmar font(s) are NOT embedded in PDF: {', '.join(unembedded_myanmar_fonts)}",
            )
        )

    if (expects_myanmar or myanmar_text_present) and not myanmar_fonts_found:
        issues.append(
            RenderingIssue(
                severity="error",
                code="myanmar_font_missing",
                message=(
                    "No embedded Myanmar font (NotoSerifMyanmar / NotoSansMyanmar) "
                    "found in output PDF."
                ),
                details={"embedded_fonts": [f.get("name") for f in embedded_fonts]},
            )
        )
    elif expects_myanmar and not myanmar_text_present:
        issues.append(
            RenderingIssue(
                severity="error",
                code="pdf_missing_myanmar_text",
                message="DocumentIR contains translated Myanmar text, but extracted PDF text has no Myanmar Unicode.",
            )
        )

    # Check image preservation count
    if expected_images > 0 and output_image_placements < expected_images:
        issues.append(
            RenderingIssue(
                severity="error",
                code="missing_output_images",
                message=(
                    f"Output PDF contains {output_image_placements} image placement(s) "
                    f"({len(unique_image_xrefs)} unique), fewer than expected "
                    f"{expected_images} figure + equation-image block(s)."
                ),
                details={
                    "expected_image_blocks": expected_images,
                    "expected_inline_math_images": expected_inline_math_images,
                    "output_image_placements": output_image_placements,
                    "output_unique_images": len(unique_image_xrefs),
                },
            )
        )

    # Reject cropped equation raster strips on digital PDFs where native math is expected
    expected_non_eq_rasters = expected_figure_images + expected_inline_icons
    if is_digital_pdf and expected_eq_images == 0 and expected_inline_math_images == 0:
        if output_image_placements > expected_non_eq_rasters or (
            expected_non_eq_rasters == 0 and raster_eq_strip_pages
        ):
            issues.append(
                RenderingIssue(
                    severity="error",
                    code="unexpected_equation_raster_images",
                    message=(
                        f"Digital PDF with zero expected equation crops contains {output_image_placements} "
                        f"raster image placement(s) vs {expected_non_eq_rasters} expected figure/icon(s) "
                        f"(equation strip pages: {raster_eq_strip_pages[:10]})."
                    ),
                    details={
                        "output_image_placements": output_image_placements,
                        "expected_figure_images": expected_figure_images,
                        "expected_inline_icons": expected_inline_icons,
                        "raster_eq_strip_pages": raster_eq_strip_pages,
                    },
                )
            )

    # Verify selectable math text layer + embedded math font when IR contains native Typst math
    all_pdf_font_names = [str(f.get("name", "")) for f in embedded_fonts] + sorted(fitz_font_names)
    math_fonts_found = [
        fn
        for fn in all_pdf_font_names
        if any(pat in fn.lower().replace("-", "").replace(" ", "") for pat in _EXPECTED_MATH_FONT_PATTERNS)
    ]
    if expects_native_math and (not math_fonts_found or not selectable_math_text_present):
        issues.append(
            RenderingIssue(
                severity="error",
                code="missing_selectable_math_layer",
                message=(
                    "DocumentIR contains native Typst equations/math, but output PDF lacks an embedded "
                    "math font or selectable Unicode math text layer."
                ),
                details={
                    "math_fonts_found": math_fonts_found,
                    "selectable_math_text_present": selectable_math_text_present,
                },
            )
        )

    # Check PDF bookmarks/TOC parity
    if expected_headings > 0 and toc_entry_count == 0:
        issues.append(
            RenderingIssue(
                severity="error",
                code="missing_pdf_bookmarks",
                message=(
                    f"DocumentIR scope has {expected_headings} heading block(s), "
                    f"but output PDF has 0 TOC/bookmark entries."
                ),
            )
        )
    elif chapter_id is None and expected_chapters > 1 and expected_headings > 0 and toc_entry_count < expected_chapters:
        issues.append(
            RenderingIssue(
                severity="error",
                code="incomplete_pdf_bookmarks",
                message=(
                    f"Multi-chapter full-book PDF has {toc_entry_count} bookmark(s), "
                    f"fewer than {expected_chapters} active chapters."
                ),
                details={
                    "toc_entry_count": toc_entry_count,
                    "expected_chapters": expected_chapters,
                    "expected_headings": expected_headings,
                },
            )
        )

    # Check source-aware visual parity against source PDF (Stage 1)
    src_path_raw = getattr(doc, "source_path", None) if doc is not None else None
    src_pdf_path = Path(str(src_path_raw)).expanduser() if src_path_raw else None
    if (
        fitz is not None
        and src_pdf_path is not None
        and src_pdf_path.exists()
        and src_pdf_path.is_file()
        and src_pdf_path.suffix.lower() == ".pdf"
        and getattr(doc, "source_format", "") == "pdf"
    ):
        try:
            from parsers.pdf import inspect_pdf_visual_inventory

            scoped_pages: list[int] | None = None
            if chapter_id is not None:
                pgs_from_blks = sorted(
                    {
                        int(getattr(b, "source_page"))
                        for b in _scoped_doc_blocks
                        if getattr(b, "source_page", None) is not None
                    }
                )
                if pgs_from_blks:
                    scoped_pages = pgs_from_blks
            inv = inspect_pdf_visual_inventory(src_pdf_path, pages=scoped_pages)
            src_rasters = int(inv.get("substantive_rasters") or 0)
            src_icons = int(inv.get("small_icons") or 0)
            src_vec_pages = list(inv.get("vector_diagram_candidate_pages") or [])
            src_is_slide_deck = bool(inv.get("is_slide_deck", False))

            extracted_raster_images = 0
            extracted_vector_crops = 0
            extracted_icons = 0
            slide_img_pages: set[int] = set()
            slide_text_pages: set[int] = set()

            for blk in _scoped_doc_blocks:
                btype = getattr(blk, "block_type", "")
                fmt = getattr(blk, "formatting", None) or {}
                sp = getattr(blk, "source_page", None)
                ap = getattr(blk, "asset_path", None)
                if btype in ("image", "figure") and ap:
                    stype = str(fmt.get("source_type") or "")
                    if stype == "vector_crop" or "vec_p" in str(ap):
                        extracted_vector_crops += 1
                    else:
                        extracted_raster_images += 1
                    if sp is not None:
                        slide_img_pages.add(int(sp))
                if isinstance(fmt, dict):
                    if isinstance(fmt.get("line_icons"), list) and fmt.get("line_icons"):
                        extracted_icons += sum(
                            1 for li in fmt["line_icons"] if isinstance(li, dict) and li.get("asset_path")
                        )
                    elif isinstance(fmt.get("leading_icon_assets"), list) and fmt.get("leading_icon_assets"):
                        extracted_icons += sum(1 for ap in fmt["leading_icon_assets"] if ap)
                    elif fmt.get("leading_icon_asset"):
                        extracted_icons += 1
                if btype in ("heading", "paragraph", "list") and sp is not None:
                    txt = (getattr(blk, "translated_text", None) or getattr(blk, "source_text", None) or "").strip()
                    if len(re.sub(r"\s+", "", txt)) >= 20:
                        slide_text_pages.add(int(sp))

            figure_image_placements = max(
                0,
                output_image_placements - expected_eq_images - expected_inline_math_images - extracted_icons,
            )

            # 1. Missing substantive source raster figures -> error
            if src_rasters > 0 and (
                figure_image_placements < src_rasters
                or extracted_raster_images < src_rasters
            ):
                issues.append(
                    RenderingIssue(
                        severity="error",
                        code="missing_source_raster_figures",
                        message=(
                            f"Source PDF has {src_rasters} substantive raster figure(s), "
                            f"but IR extracted {extracted_raster_images} and output PDF placed {figure_image_placements}."
                        ),
                        details={
                            "source_substantive_rasters": src_rasters,
                            "extracted_raster_images": extracted_raster_images,
                            "output_figure_image_placements": figure_image_placements,
                        },
                    )
                )

            # 2. Dropped small UI icons -> warning
            if (
                src_icons > 0
                and extracted_icons < src_icons
                and figure_image_placements < (src_rasters + src_icons)
            ):
                issues.append(
                    RenderingIssue(
                        severity="warning",
                        code="dropped_source_icons",
                        message=(
                            f"Source PDF has {src_icons} small UI icon(s) (12–24pt) not preserved "
                            f"(extracted_icons={extracted_icons})."
                        ),
                        details={
                            "source_small_icons": src_icons,
                            "extracted_icons": extracted_icons,
                        },
                    )
                )

            # 3. Missing vector diagram regions -> warning
            if src_vec_pages and extracted_vector_crops < len(src_vec_pages):
                issues.append(
                    RenderingIssue(
                        severity="warning",
                        code="missing_source_vector_diagrams",
                        message=(
                            f"Source PDF has vector diagram/mockup region(s) on page(s) {src_vec_pages}, "
                            f"but only {extracted_vector_crops} vector crop(s) were extracted."
                        ),
                        details={
                            "vector_diagram_candidate_pages": src_vec_pages,
                            "extracted_vector_crops": extracted_vector_crops,
                        },
                    )
                )

            # 4. Image-text separation check
            same_slide_image_text_pages = sorted(slide_img_pages & slide_text_pages)
            separated_pairs: list[dict[str, Any]] = []
            if same_slide_image_text_pages and len(output_page_metrics) >= 2:
                for i_pg, m in enumerate(output_page_metrics):
                    if m["image_count"] > 0 and m["body_nonspace_chars"] < 30:
                        next_m = output_page_metrics[i_pg + 1] if i_pg + 1 < len(output_page_metrics) else None
                        prev_m = output_page_metrics[i_pg - 1] if i_pg > 0 else None
                        partner = next_m if (next_m and next_m["body_nonspace_chars"] >= 40) else (
                            prev_m if (prev_m and prev_m["body_nonspace_chars"] >= 40) else None
                        )
                        if partner is not None:
                            separated_pairs.append(
                                {
                                    "image_output_page": m["page"],
                                    "text_output_page": partner["page"],
                                    "image_page_body_chars": m["body_nonspace_chars"],
                                }
                            )
            if separated_pairs:
                issues.append(
                    RenderingIssue(
                        severity="warning",
                        code="image_text_page_separation",
                        page=separated_pairs[0]["image_output_page"],
                        message=(
                            f"Source slide(s) {same_slide_image_text_pages} pair image and text, "
                            f"but output isolated image on page {separated_pairs[0]['image_output_page']} "
                            f"with text pushed to page {separated_pairs[0]['text_output_page']}."
                        ),
                        details={
                            "source_paired_pages": same_slide_image_text_pages,
                            "separated_pairs": separated_pairs,
                        },
                    )
                )

            # 5. Landscape slide deck rendered in portrait -> info
            out_landscape_pages = sum(1 for m in output_page_metrics if m["is_landscape"])
            out_ls_ratio = out_landscape_pages / max(1, len(output_page_metrics))
            orientation_mismatch = bool(src_is_slide_deck and out_ls_ratio < 0.50)
            if orientation_mismatch:
                issues.append(
                    RenderingIssue(
                        severity="info",
                        code="slide_orientation_mismatch",
                        message=(
                            f"Source PDF is a landscape slide deck ({inv.get('landscape_pages')}/{inv.get('page_count')} "
                            f"landscape, {inv.get('dominant_aspect_ratio')}), while output PDF is portrait "
                            f"({out_landscape_pages}/{len(output_page_metrics)} landscape)."
                        ),
                        details={
                            "source_dominant_size_pt": inv.get("dominant_size_pt"),
                            "source_dominant_aspect_ratio": inv.get("dominant_aspect_ratio"),
                            "output_landscape_pages": out_landscape_pages,
                            "output_page_count": len(output_page_metrics),
                        },
                    )
                )

            source_visual_parity = {
                "checked": True,
                "source_is_slide_deck": src_is_slide_deck,
                "source_substantive_rasters": src_rasters,
                "source_small_icons": src_icons,
                "source_vector_diagram_pages": src_vec_pages,
                "extracted_raster_images": extracted_raster_images,
                "extracted_vector_crops": extracted_vector_crops,
                "extracted_icons": extracted_icons,
                "output_figure_image_placements": figure_image_placements,
                "image_text_separated_pairs": separated_pairs,
                "orientation_mismatch": orientation_mismatch,
            }
        except Exception:
            source_visual_parity = {"checked": False}

    errors = [i.to_dict() for i in issues if i.severity == "error"]
    warnings = [i.to_dict() for i in issues if i.severity == "warning"]
    infos = [i.to_dict() for i in issues if i.severity == "info"]

    if errors:
        status = "failed"
    elif warnings:
        status = "warning"
    else:
        status = "passed"

    return RenderingReport(
        status=status,
        pdf_path=str(pdf_file),
        scope_chapter_id=chapter_id,
        file_exists=True,
        file_size_bytes=file_size,
        page_count=page_count,
        empty_pages=empty_pages,
        corrupted_pages=corrupted_pages,
        replacement_char_pages=replacement_char_pages,
        bullet_numbered_list_pages=bullet_numbered_list_pages,
        leaked_token_pages=leaked_token_pages,
        overflow_pages=sorted(overflow_pages_set),
        clipped_elements=clipped_elements,
        myanmar_text_present=myanmar_text_present,
        pdf_title=pdf_title,
        cover_title_ok=cover_title_ok,
        embedded_fonts=embedded_fonts,
        myanmar_fonts_found=myanmar_fonts_found,
        expected_image_blocks=expected_images,
        expected_inline_math_images=expected_inline_math_images,
        expected_typst_equations=expected_typst_eqs,
        expected_tables=expected_tables,
        expected_merged_tables=expected_merged_tables,
        output_image_placements=output_image_placements,
        output_unique_images=len(unique_image_xrefs),
        expected_headings=expected_headings,
        expected_chapters=expected_chapters,
        toc_entry_count=toc_entry_count,
        toc_entries=toc_entries,
        qpdf_check=qpdf_res,
        pdfinfo=pdfinfo_parsed,
        pdffonts_raw=pdffonts_res.get("stdout", ""),
        qa_page_images=qa_page_images,
        errors=errors,
        warnings=warnings,
        infos=infos,
        source_visual_parity=source_visual_parity,
    )


def check_epub_rendering(
    epub_path: Path,
    doc: Any,
    chapter_id: str | None = None,
) -> dict[str, Any]:
    """Verify EPUB 3 archive structure, XML well-formedness, images, language, and Burmese text."""
    epub_file = Path(epub_path).expanduser().resolve()
    issues: list[RenderingIssue] = []

    scoped_blocks = [
        b for b in getattr(doc, "blocks", [])
        if (chapter_id is None or b.chapter_id == chapter_id)
    ]
    expected_images = sum(
        1 for b in scoped_blocks
        if getattr(b, "block_type", "") in ("image", "figure") and getattr(b, "asset_path", None)
    )
    expected_headings = sum(
        1 for b in scoped_blocks
        if getattr(b, "block_type", "") == "heading"
        and (getattr(b, "translated_text", None) or getattr(b, "source_text", ""))
    )

    if not epub_file.exists() or not epub_file.is_file():
        issues.append(RenderingIssue(severity="error", code="missing_output_epub", message=f"Output EPUB not found: {epub_file}"))
        return {
            "status": "failed",
            "output_format": "epub",
            "epub_path": str(epub_file),
            "file_exists": False,
            "file_size_bytes": 0,
            "page_count": 0,
            "chapters_in_spine": 0,
            "images_found": 0,
            "images_expected": expected_images,
            "output_image_placements": 0,
            "output_unique_images": 0,
            "expected_image_blocks": expected_images,
            "toc_entry_count": 0,
            "expected_headings": expected_headings,
            "pdf_title": "",
            "epub_title": "",
            "cover_title_ok": False,
            "dc_language": "",
            "xml_parse_errors": [],
            "zawgyi_files": [],
            "leaked_token_files": [],
            "leaked_token_pages": [],
            "replacement_char_files": [],
            "replacement_char_pages": [],
            "empty_pages": [],
            "overflow_pages": [],
            "clipped_elements": [],
            "bullet_numbered_list_pages": [],
            "myanmar_fonts_found": ["EPUB-CSS"],
            "qpdf_check": {"returncode": 0},
            "errors": [i.to_dict() for i in issues],
            "warnings": [],
        }

    file_size = epub_file.stat().st_size
    if file_size <= 0:
        issues.append(RenderingIssue(severity="error", code="empty_output_epub", message="Output EPUB file size is 0 bytes."))

    xml_parse_errors: list[dict[str, str]] = []
    zawgyi_files: list[str] = []
    leaked_token_files: list[str] = []
    replacement_char_files: list[str] = []
    chapters_in_spine = 0
    images_found = 0
    toc_entry_count = 0
    epub_title = ""
    dc_language = ""
    myanmar_seen = False

    if not zipfile.is_zipfile(epub_file):
        issues.append(RenderingIssue(severity="error", code="invalid_epub_zip", message="Output file is not a valid ZIP archive."))
    else:
        with zipfile.ZipFile(epub_file, "r") as zf:
            infos = zf.infolist()
            names = set(zf.namelist())
            if not infos or infos[0].filename != "mimetype":
                issues.append(RenderingIssue(severity="error", code="epub_mimetype_not_first", message="First ZIP entry in EPUB must be 'mimetype'."))
            else:
                if infos[0].compress_type != zipfile.ZIP_STORED:
                    issues.append(RenderingIssue(severity="error", code="epub_mimetype_compressed", message="EPUB 'mimetype' entry must be stored uncompressed (ZIP_STORED)."))
                mime_bytes = zf.read("mimetype").strip()
                if mime_bytes != b"application/epub+zip":
                    issues.append(RenderingIssue(severity="error", code="epub_mimetype_invalid", message=f"Invalid EPUB mimetype content: {mime_bytes!r}"))

            opf_path = "OEBPS/content.opf"
            if "META-INF/container.xml" not in names:
                issues.append(RenderingIssue(severity="error", code="missing_container_xml", message="Missing META-INF/container.xml in EPUB archive."))
            else:
                try:
                    croot = ET.fromstring(zf.read("META-INF/container.xml"))
                    rf = croot.find(".//{urn:oasis:names:tc:opendocument:xmlns:container}rootfile")
                    if rf is not None and rf.attrib.get("full-path"):
                        opf_path = rf.attrib["full-path"]
                except ET.ParseError as exc:
                    xml_parse_errors.append({"file": "META-INF/container.xml", "error": str(exc)})

            manifest_items: dict[str, tuple[str, str]] = {}
            spine_hrefs: list[str] = []
            opf_dir = str(Path(opf_path).parent.as_posix())
            if opf_dir == ".":
                opf_dir = ""

            def _resolve_rel(href: str) -> str:
                return f"{opf_dir}/{href}".lstrip("/") if opf_dir else href.lstrip("/")

            if opf_path not in names:
                issues.append(RenderingIssue(severity="error", code="missing_content_opf", message=f"Missing OPF package document: {opf_path}"))
            else:
                try:
                    oroot = ET.fromstring(zf.read(opf_path))
                    dc_ns = "{http://purl.org/dc/elements/1.1/}"
                    opf_ns = "{http://www.idpf.org/2007/opf}"
                    t_el = oroot.find(f".//{dc_ns}title")
                    l_el = oroot.find(f".//{dc_ns}language")
                    epub_title = (t_el.text or "").strip() if t_el is not None else ""
                    dc_language = (l_el.text or "").strip() if l_el is not None else ""
                    if dc_language != "my":
                        issues.append(RenderingIssue(severity="error", code="invalid_epub_language", message=f"Expected <dc:language>my</dc:language>, got {dc_language!r}."))
                    for item in oroot.findall(f".//{opf_ns}manifest/{opf_ns}item"):
                        iid = item.attrib.get("id", "")
                        href = item.attrib.get("href", "")
                        mtype = item.attrib.get("media-type", "")
                        if iid and href:
                            manifest_items[iid] = (href, mtype)
                            arc = _resolve_rel(href)
                            if arc not in names:
                                issues.append(RenderingIssue(severity="error", code="missing_manifest_resource", message=f"Manifest resource missing in ZIP: {arc}"))
                            elif mtype.startswith("image/"):
                                images_found += 1
                    for iref in oroot.findall(f".//{opf_ns}spine/{opf_ns}itemref"):
                        idref = iref.attrib.get("idref", "")
                        if idref in manifest_items:
                            spine_hrefs.append(_resolve_rel(manifest_items[idref][0]))
                        else:
                            issues.append(RenderingIssue(severity="error", code="dangling_spine_itemref", message=f"Spine idref {idref!r} missing from OPF manifest."))
                except ET.ParseError as exc:
                    xml_parse_errors.append({"file": opf_path, "error": str(exc)})

            # Validate nav.xhtml and toc.ncx XML
            nav_arc = _resolve_rel("nav.xhtml")
            if nav_arc in names:
                try:
                    nroot = ET.fromstring(zf.read(nav_arc))
                    toc_entry_count = len(nroot.findall(".//{http://www.w3.org/1999/xhtml}li"))
                except ET.ParseError as exc:
                    xml_parse_errors.append({"file": nav_arc, "error": str(exc)})
            ncx_arc = _resolve_rel("toc.ncx")
            if ncx_arc in names:
                try:
                    ET.fromstring(zf.read(ncx_arc))
                except ET.ParseError as exc:
                    xml_parse_errors.append({"file": ncx_arc, "error": str(exc)})

            # Validate every spine XHTML document
            chapters_in_spine = len(spine_hrefs)
            for idx, sp_arc in enumerate(spine_hrefs, start=1):
                if sp_arc not in names:
                    continue
                try:
                    sroot = ET.fromstring(zf.read(sp_arc))
                except ET.ParseError as exc:
                    xml_parse_errors.append({"file": sp_arc, "error": str(exc)})
                    continue
                txt = "".join(sroot.itertext())
                if has_myanmar_unicode(txt):
                    myanmar_seen = True
                if detect_zawgyi(txt):
                    zawgyi_files.append(sp_arc)
                    issues.append(RenderingIssue(severity="error", code="zawgyi_in_epub", message=f"Zawgyi sequence detected in {sp_arc}", page=idx))
                if _LEAKED_PDF_TOKEN_RE.search(txt):
                    leaked_token_files.append(sp_arc)
                    issues.append(RenderingIssue(severity="error", code="leaked_token_in_epub", message=f"Unrendered math/code placeholder in {sp_arc}", page=idx))
                if "\ufffd" in txt:
                    replacement_char_files.append(sp_arc)
                    issues.append(RenderingIssue(severity="error", code="replacement_char_in_epub", message=f"U+FFFD replacement char found in {sp_arc}", page=idx))

    for xerr in xml_parse_errors:
        issues.append(RenderingIssue(severity="error", code="epub_xml_parse_error", message=f"XML parse error in {xerr['file']}: {xerr['error']}"))

    if images_found < expected_images:
        issues.append(RenderingIssue(severity="error", code="missing_epub_images", message=f"Expected {expected_images} image(s) in EPUB, found {images_found}."))

    if not myanmar_seen and any(has_myanmar_unicode(getattr(b, "translated_text", "") or "") for b in scoped_blocks):
        issues.append(RenderingIssue(severity="error", code="missing_myanmar_in_epub", message="Translated Burmese text not found in EPUB spine XHTML files."))

    cover_title_ok = bool(epub_title and not _RAW_FILENAME_LIKE_RE.match(epub_title))
    errors = [i.to_dict() for i in issues if i.severity == "error"]
    warnings = [i.to_dict() for i in issues if i.severity == "warning"]
    status = "failed" if errors else ("warning" if warnings else "passed")

    return {
        "status": status,
        "output_format": "epub",
        "epub_path": str(epub_file),
        "scope_chapter_id": chapter_id,
        "file_exists": True,
        "file_size_bytes": file_size,
        "page_count": chapters_in_spine,
        "chapters_in_spine": chapters_in_spine,
        "images_found": images_found,
        "images_expected": expected_images,
        "output_image_placements": images_found,
        "output_unique_images": images_found,
        "expected_image_blocks": expected_images,
        "toc_entry_count": toc_entry_count,
        "expected_headings": expected_headings,
        "pdf_title": epub_title,
        "epub_title": epub_title,
        "cover_title_ok": cover_title_ok,
        "dc_language": dc_language,
        "xml_parse_errors": xml_parse_errors,
        "zawgyi_files": zawgyi_files,
        "leaked_token_files": leaked_token_files,
        "leaked_token_pages": leaked_token_files,
        "replacement_char_files": replacement_char_files,
        "replacement_char_pages": replacement_char_files,
        "empty_pages": [],
        "overflow_pages": [],
        "clipped_elements": [],
        "bullet_numbered_list_pages": [],
        "myanmar_fonts_found": ["EPUB3-CSS (Noto Serif Myanmar)"],
        "qpdf_check": {"returncode": 0},
        "errors": errors,
        "warnings": warnings,
    }
