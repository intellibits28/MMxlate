"""Digital PDF inspection and structured DocumentIR extraction via PyMuPDF."""

from __future__ import annotations

import gc
import io
import logging
import re
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Sequence

import pymupdf as fitz  # PyMuPDF

from engine.ir import ChapterInfo, ContentBlock, DocumentIR, MathStatus, set_math_status

logger = logging.getLogger(__name__)
from parsers.base import (
    BaseParser,
    InspectionReport,
    compute_file_sha256,
    extract_references,
    make_doc_id,
)
from processors.images import (
    ExtractedIcon,
    ExtractedImage,
    extract_page_icons,
    extract_page_images,
    link_images_to_captions,
)
from processors.mathematics import (
    analyze_text_block_math,
    cell_has_complex_math,
    extract_inline_math_for_block,
    filter_fraction_bar_drawings,
    merge_fragmented_equation_items,
    merge_overlapping_prose_items,
    reconstruct_block_to_typst_math,
    reconstruct_region_to_typst_math,
    reconstruct_spans_to_typst_math,
    render_equation_crop,
    split_glued_equation_lines,
)
from processors.ocr_guardrail import has_usable_text_layer, should_ocr_page

PDF_PARSER_VERSION = "1.3.0"


def _classify_aspect_ratio_label(width_pt: float, height_pt: float) -> str:
    """Return canonical aspect-ratio label such as '16:9', '4:3', or 'W:1'."""
    if width_pt <= 0 or height_pt <= 0:
        return "unknown"
    ratio = width_pt / height_pt
    if 1.70 <= ratio <= 1.85:
        return "16:9"
    if 1.55 <= ratio <= 1.66:
        return "16:10"
    if 1.45 <= ratio <= 1.54:
        return "3:2"
    if 1.28 <= ratio <= 1.38:
        return "4:3"
    return f"{ratio:.2f}:1"


def _rect_iou(a: list[float], b: list[float]) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, area_a + area_b - inter)


def inspect_pdf_page_visuals(
    page: fitz.Page,
    *,
    nonspace_chars: int | None = None,
) -> dict[str, Any]:
    """Read-only per-page geometry, raster/icon classification, and vector diagram inventory."""
    rect = page.rect
    pw = max(1.0, float(rect.width))
    ph = max(1.0, float(rect.height))
    page_area = pw * ph
    aspect_ratio = round(pw / ph, 4)
    is_landscape = pw > ph * 1.15
    orientation = "landscape" if is_landscape else "portrait"

    if nonspace_chars is None:
        text = page.get_text("text") or ""
        nonspace_chars = len(re.sub(r"\s+", "", text))

    try:
        img_infos = page.get_image_info(xrefs=True) or []
    except Exception:
        img_infos = []

    raw_rasters: list[dict[str, Any]] = []
    for info in img_infos:
        bb = info.get("bbox")
        if not bb or len(bb) != 4:
            continue
        clipped = [
            max(float(rect.x0), float(bb[0])),
            max(float(rect.y0), float(bb[1])),
            min(float(rect.x1), float(bb[2])),
            min(float(rect.y1), float(bb[3])),
        ]
        pt_w = max(0.0, clipped[2] - clipped[0])
        pt_h = max(0.0, clipped[3] - clipped[1])
        if pt_w < 12.0 or pt_h < 12.0:
            continue
        aspect = pt_w / max(1e-6, pt_h)
        if (aspect > 18.0 and pt_h < 22.0) or (aspect < (1.0 / 18.0) and pt_w < 22.0):
            continue
        area_ratio = (pt_w * pt_h) / page_area
        if area_ratio > 0.92 and nonspace_chars > 250:
            continue
        raw_rasters.append(
            {
                "bbox": clipped,
                "pt_w": pt_w,
                "pt_h": pt_h,
                "px_w": int(info.get("width", 0) or 0),
                "px_h": int(info.get("height", 0) or 0),
                "area_ratio": area_ratio,
                "xref": int(info.get("xref", 0) or 0),
            }
        )

    # Deduplicate overlapping scrim/background stacks (IoU >= 0.90) on the same page
    unique_rasters: list[dict[str, Any]] = []
    overlay_scrim_count = 0
    for item in raw_rasters:
        matched_idx = None
        for idx, existing in enumerate(unique_rasters):
            if _rect_iou(item["bbox"], existing["bbox"]) >= 0.90:
                matched_idx = idx
                break
        if matched_idx is not None:
            overlay_scrim_count += 1
        else:
            unique_rasters.append(item)

    substantive_rasters = 0
    small_icons = 0
    raster_area = 0.0
    for item in unique_rasters:
        pt_w, pt_h = item["pt_w"], item["pt_h"]
        px_w, px_h = item["px_w"], item["px_h"]
        if (
            pt_w >= 24.0
            and pt_h >= 24.0
            and (px_w == 0 or px_w >= 40)
            and (px_h == 0 or px_h >= 40)
        ):
            substantive_rasters += 1
            raster_area += pt_w * pt_h
        elif (
            pt_w >= 12.0
            and pt_h >= 12.0
            and (pt_w < 24.0 or pt_h < 24.0)
            and (px_w == 0 or px_w >= 32)
            and (px_h == 0 or px_h >= 32)
        ):
            small_icons += 1

    hero_overlay_stack = bool(
        overlay_scrim_count > 0
        and any(it["area_ratio"] >= 0.80 for it in unique_rasters)
    )

    # Vector diagram candidate inspection (read-only)
    try:
        drawings = page.get_drawings() or []
    except Exception:
        drawings = []

    non_bg: list[dict[str, Any]] = []
    containers: list[dict[str, Any]] = []
    for d in drawings:
        r = d.get("rect")
        if r is None:
            continue
        x0 = max(float(rect.x0), float(r.x0))
        y0 = max(float(rect.y0), float(r.y0))
        x1 = min(float(rect.x1), float(r.x1))
        y1 = min(float(rect.y1), float(r.y1))
        dw = max(0.0, x1 - x0)
        dh = max(0.0, y1 - y0)
        if dw <= 0.2 and dh <= 0.2:
            continue
        if (dw * dh) / page_area > 0.85 or (dw > pw * 0.92 and dh > ph * 0.85):
            continue
        if dh < 2.0 and dw > pw * 0.45 and (y0 < ph * 0.14 or y1 > ph * 0.86 or dw > pw * 0.65):
            continue
        if dw < 2.0 and dh > ph * 0.35 and (x0 < pw * 0.12 or x1 > pw * 0.88):
            continue
        items = d.get("items") or []
        dtype = str(d.get("type") or "")
        entry = {
            "bbox": [x0, y0, x1, y1],
            "w": dw,
            "h": dh,
            "items": items,
            "type": dtype,
            "fill": d.get("fill"),
            "color": d.get("color"),
        }
        non_bg.append(entry)
        # Candidate card / panel container rect
        if dw >= 100.0 and dh >= 80.0 and (d.get("fill") is not None or d.get("color") is not None):
            containers.append(entry)

    diagram_regions = 0
    for c_idx, cont in enumerate(containers):
        cb = cont["bbox"]
        cw, ch = cont["w"], cont["h"]
        # Skip outer container if a tighter inner container completely lives inside it? Keep parent if it owns chart primitives
        plot_strokes = 0
        dots_or_rings = 0
        bars_or_subboxes = 0
        non_edge_internals = 0
        for d in non_bg:
            if d is cont:
                continue
            db = d["bbox"]
            dw, dh = d["w"], d["h"]
            # Skip same-sized overlapping border frames
            if _rect_iou(cb, db) >= 0.85:
                continue
            cx = (db[0] + db[2]) / 2.0
            cy = (db[1] + db[3]) / 2.0
            inside = (cb[0] - 2.0 <= cx <= cb[2] + 2.0) and (cb[1] - 2.0 <= cy <= cb[3] + 2.0)
            if not inside:
                continue
            # Ignore single thin accent top/left stripes <= 8pt along container edge
            is_edge_stripe = (
                (dh <= 8.0 and dw >= cw * 0.70 and (db[1] - cb[1] <= 8.0 or cb[3] - db[3] <= 8.0))
                or (dw <= 8.0 and dh >= ch * 0.70 and (db[0] - cb[0] <= 8.0 or cb[2] - db[2] <= 8.0))
            )
            if is_edge_stripe:
                continue
            non_edge_internals += 1
            items = d["items"]
            dtype = d["type"]
            if dtype in ("s", "fs") and ((len(items) >= 2 and (dw >= 18.0 or dh >= 18.0)) or (dw >= 18.0 and dh >= 18.0)):
                plot_strokes += 1
            elif 4.0 <= dw <= 65.0 and 4.0 <= dh <= 65.0 and len(items) >= 8:
                dots_or_rings += 1
            elif dw >= 12.0 and dh >= 6.0:
                bars_or_subboxes += 1
        if (
            plot_strokes >= 1
            or dots_or_rings >= 2
            or bars_or_subboxes >= 3
            or (bars_or_subboxes >= 1 and non_edge_internals >= 3)
        ):
            diagram_regions += 1

    # Fallback: unboxed vector plots (>= 8 non-table/non-timeline primitives inside one cluster)
    if diagram_regions == 0 and len(non_bg) >= 8:
        non_axis_paths = 0
        unboxed_dots = 0
        for d in non_bg:
            dw, dh = d["w"], d["h"]
            if 4.0 <= dw <= 65.0 and 4.0 <= dh <= 65.0 and len(d["items"]) >= 8:
                unboxed_dots += 1
            elif d["type"] in ("s", "fs"):
                has_non_ortho = any(
                    isinstance(it, (list, tuple))
                    and it
                    and (
                        str(it[0]) == "c"
                        or (
                            str(it[0]) == "l"
                            and len(it) >= 3
                            and abs(float(it[1].x) - float(it[2].x)) > 1.5
                            and abs(float(it[1].y) - float(it[2].y)) > 1.5
                        )
                    )
                    for it in d["items"]
                )
                if has_non_ortho or len(d["items"]) >= 3:
                    non_axis_paths += 1
        if unboxed_dots >= 4 or non_axis_paths >= 2:
            diagram_regions = 1

    return {
        "width_pt": round(pw, 1),
        "height_pt": round(ph, 1),
        "aspect_ratio": aspect_ratio,
        "aspect_ratio_label": _classify_aspect_ratio_label(pw, ph),
        "is_landscape": is_landscape,
        "orientation": orientation,
        "raw_image_refs": len(img_infos),
        "placed_unique_rasters": len(unique_rasters),
        "substantive_rasters": substantive_rasters,
        "small_icons": small_icons,
        "overlay_scrim_count": overlay_scrim_count,
        "hero_overlay_stack": hero_overlay_stack,
        "image_area_ratio": round(min(1.0, raster_area / page_area), 3),
        "non_bg_drawings": len(non_bg),
        "vector_diagram_regions": diagram_regions,
        "has_vector_diagram_candidate": diagram_regions > 0,
    }


def inspect_pdf_visual_inventory(
    source: str | Path | fitz.Document,
    *,
    pages: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Build a document-level read-only slide & visual inventory across selected PDF pages."""
    opened_doc: fitz.Document | None = None
    doc: fitz.Document
    if isinstance(source, (str, Path)):
        src_p = Path(source).expanduser().resolve()
        opened_doc = fitz.open(str(src_p))
        doc = opened_doc
    else:
        doc = source

    try:
        total_pages = doc.page_count
        target_pages = (
            [p for p in pages if 1 <= int(p) <= total_pages]
            if pages is not None
            else list(range(1, total_pages + 1))
        )
        per_page: dict[int, dict[str, Any]] = {}
        landscape_pages = 0
        portrait_pages = 0
        size_counter: Counter[tuple[float, float]] = Counter()
        ratio_label_counter: Counter[str] = Counter()
        substantive_rasters = 0
        small_icons = 0
        vector_diagram_candidate_pages: list[int] = []
        hero_overlay_pages: list[int] = []

        for pg_num in target_pages:
            vis = inspect_pdf_page_visuals(doc[pg_num - 1])
            per_page[pg_num] = vis
            if vis["is_landscape"]:
                landscape_pages += 1
            else:
                portrait_pages += 1
            size_counter[(vis["width_pt"], vis["height_pt"])] += 1
            ratio_label_counter[vis["aspect_ratio_label"]] += 1
            substantive_rasters += int(vis["substantive_rasters"])
            small_icons += int(vis["small_icons"])
            if vis["has_vector_diagram_candidate"]:
                vector_diagram_candidate_pages.append(pg_num)
            if vis["hero_overlay_stack"]:
                hero_overlay_pages.append(pg_num)

        cnt = len(target_pages)
        landscape_ratio = round(landscape_pages / max(1, cnt), 4) if cnt else 0.0
        is_slide_deck = bool(cnt >= 1 and landscape_ratio >= 0.70)
        dom_size = list(size_counter.most_common(1)[0][0]) if size_counter else [0.0, 0.0]
        dom_ratio_label = ratio_label_counter.most_common(1)[0][0] if ratio_label_counter else "unknown"

        return {
            "page_count": cnt,
            "landscape_pages": landscape_pages,
            "portrait_pages": portrait_pages,
            "landscape_ratio": landscape_ratio,
            "is_slide_deck": is_slide_deck,
            "dominant_size_pt": dom_size,
            "dominant_aspect_ratio": dom_ratio_label,
            "substantive_rasters": substantive_rasters,
            "small_icons": small_icons,
            "vector_diagram_candidate_pages": vector_diagram_candidate_pages,
            "hero_overlay_pages": hero_overlay_pages,
            "per_page": per_page,
        }
    finally:
        if opened_doc is not None:
            opened_doc.close()


_MONOSPACE_FONT_RE = re.compile(
    r"(?:Courier|Consolas|Monaco|Menlo|DejaVuSansMono|LiberationMono|"
    r"Inconsolata|CMTT|LMMono|SourceCodePro|FiraCode|UbuntuMono|JetBrainsMono|Mono)",
    re.IGNORECASE,
)

_CAPTION_RE = re.compile(
    r"^\s*(?:Figure|Fig\.?|Table|Tab\.?|Diagram|Chart|Scheme|Plate|Algorithm|Listing)\s+"
    r"\d+(?:\.\d+)?[A-Za-z]?"
    r"(?:[\.\:\-–—]|\s+(?!(?:shows?|illustrates?|presents?|compares?|summarizes?|lists?|depicts?|"
    r"demonstrates?|reports?|gives?|contains?|plots?|is|are|was|were|in|on|at|and|or|can|may|will|also|above|below)\b))",
    re.IGNORECASE,
)

_PUA_ICON_RE = re.compile(r"[\uE000-\uF8FF]+")

_LIST_ITEM_RE = re.compile(
    r"^\s*(?:[•◦▪▸►–—\-\*☐☑✓]\s+|\d{1,3}[\.\)]\s+|\([a-zA-Z0-9]{1,3}\)\s+|[a-zA-Z]\)\s+|[ivxIVX]{1,4}\.\s+)"
)

_FOOTNOTE_START_RE = re.compile(r"^\s*(?:\d{1,2}|[\*†‡§])\s+[A-Za-z]")

_PAGE_NUMBER_RE = re.compile(r"^\s*(?:page\s*)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?\s*$", re.IGNORECASE)

_ORDERED_LIST_START_RE = re.compile(
    r"^\s*(?:\d{1,4}[\.\)]|\(\d{1,4}\)|[ivxIVX]{1,6}[\.\)]|\([ivxIVX]{1,6}\)|[a-zA-Z][\.\)]|\([a-zA-Z]\))\s+"
)

_GENERIC_PDF_TITLE_RE = re.compile(
    r"^(?:untitled|document\d*|microsoft\s+word\s*[-–—].*|powerpoint\s+presentation|"
    r"slide\s+\d+|page\s+\d+|\d{4}\.\d{4,5}(?:v\d+)?|[\w\-]+\.pdf)$",
    re.IGNORECASE,
)


def _is_generic_pdf_title(title: str, source_path: Path) -> bool:
    """Return True when a PDF title is empty, generic, or just the raw filename stem."""
    t = (title or "").strip()
    if not t or len(t) < 2:
        return True
    stem = source_path.stem.strip()
    norm_t = re.sub(r"[\s_\-]+", " ", t).strip().lower()
    norm_stem = re.sub(r"[\s_\-]+", " ", stem).strip().lower()
    if norm_t == norm_stem:
        return True
    if _GENERIC_PDF_TITLE_RE.match(t):
        return True
    # Filename-like slug with multiple underscores/hyphens and no spaces
    if " " not in t and (t.count("_") >= 2 or t.count("-") >= 3):
        return True
    return False


_LIGATURE_TOKEN_RE = re.compile(r"[A-Za-z]*[\ufb00-\ufb06]+[A-Za-z]*")
_SENTENCE_END_CHARS = (".", "!", "?", ":", ";", '"', "'", "”", ")", "]", "—", "–")


def _annotate_extraction_telemetry(blocks: list[ContentBlock]) -> None:
    """Populate read-only extraction uncertainty flags in `block.formatting` without mutating `source_text`."""
    page_prose: dict[int, list[ContentBlock]] = {}
    for blk in blocks:
        src = blk.source_text or ""
        fmt = blk.formatting if isinstance(blk.formatting, dict) else {}
        blk.formatting = fmt

        notdef_cnt = src.count("\ufffd") + src.count(".notdef")
        if notdef_cnt > 0:
            fmt["notdef_count"] = notdef_cnt

        ligs = _LIGATURE_TOKEN_RE.findall(src)
        if ligs:
            dedup_ligs: list[str] = []
            for item in ligs:
                if item not in dedup_ligs:
                    dedup_ligs.append(item)
            fmt["ligature_artifacts"] = dedup_ligs[:8]

        if (
            blk.block_type in {"paragraph", "list_item"}
            and blk.source_page is not None
            and (blk.translation_status or "").lower() != "skipped"
            and src.strip()
        ):
            page_prose.setdefault(int(blk.source_page), []).append(blk)

    for pg in sorted(page_prose):
        cur_list = page_prose[pg]
        nxt_list = page_prose.get(pg + 1)
        if not cur_list or not nxt_list:
            continue
        last_blk = cur_list[-1]
        next_blk = nxt_list[0]
        last_txt = (last_blk.source_text or "").rstrip()
        next_txt = (next_blk.source_text or "").lstrip()
        if not last_txt or not next_txt:
            continue
        ends_incomplete = (
            not last_txt.endswith(_SENTENCE_END_CHARS)
            and (last_txt[-1].isalpha() or last_txt.endswith(("-", ",")))
        )
        starts_lower = next_txt[0].islower()
        if ends_incomplete and starts_lower:
            last_blk.formatting["split_sentence_boundary"] = True


def _derive_extracted_title(
    raw_title: str,
    source_path: Path,
    blocks: list[ContentBlock],
    body_font_size: float,
) -> str:
    """Derive a clean document title from the first meaningful heading/title block if metadata lacks one."""
    if not _is_generic_pdf_title(raw_title, source_path):
        return raw_title.strip()

    if blocks:
        first_page = min((b.source_page for b in blocks if b.source_page is not None), default=1)
        first_page_blocks = [
            b for b in blocks
            if b.source_page == first_page
            and b.block_type not in ("header", "footer", "image", "figure", "equation", "code", "table")
            and (b.source_text or "").strip()
        ]
        # 1. Prefer first meaningful heading block on first page
        for blk in first_page_blocks:
            if blk.block_type == "heading":
                cand = re.sub(r"\s+", " ", blk.source_text).strip()
                if 3 <= len(cand) <= 220 and not cand.isdigit():
                    return cand
        # 2. Otherwise prefer first prominent bold / larger-font / ALL-CAPS title paragraph on first page
        for blk in first_page_blocks[:8]:
            if blk.block_type != "paragraph":
                continue
            cand = re.sub(r"\s+", " ", blk.source_text).strip()
            if not (8 <= len(cand) <= 220) or cand.endswith("."):
                continue
            fmt = blk.formatting or {}
            is_bold = bool(fmt.get("is_bold"))
            fsize = float(fmt.get("font_size", body_font_size) or body_font_size)
            letters = [ch for ch in cand if ch.isalpha()]
            is_all_caps = bool(letters) and (sum(1 for ch in letters if ch.isupper()) / len(letters)) >= 0.85
            if is_bold or fsize >= body_font_size * 1.12 or is_all_caps:
                return cand

    return raw_title.strip() or source_path.stem


def _bbox_overlap_ratio(a: list[float], b: list[float]) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    return inter / area_a


def _normalize_margin_signature(text: str) -> str:
    """Normalize text for running header/footer repetition detection."""
    collapsed = re.sub(r"\s+", " ", text).strip().lower()
    return re.sub(r"\d+", "#", collapsed)


_COMPOUND_HYPHEN_PREFIXES = frozenset(
    {
        "low",
        "high",
        "real",
        "multi",
        "tri",
        "bi",
        "single",
        "two",
        "three",
        "non",
        "pre",
        "post",
        "self",
        "cross",
        "on",
        "off",
        "in",
        "out",
        "app",
        "local",
        "unit",
        "time",
        "signal",
        "known",
        "side",
        "pure",
        "half",
        "sub",
        "auto",
        "co",
        "re",
        "micro",
        "macro",
        "wide",
        "full",
        "mid",
        "long",
        "short",
        "end",
        "open",
        "zero",
        "well",
        "ill",
        "anti",
        "meta",
        "inter",
        "intra",
        "over",
        "under",
        "up",
        "down",
    }
)


def _join_hyphenated_wrap(left: str, right: str) -> str:
    """Join wrapped PDF lines, preserving compound hyphens for known prefixes."""
    last_tok = left.rsplit(None, 1)[-1] if left else ""
    if (
        left.endswith("-")
        and len(left) >= 2
        and left[-2].isalpha()
        and "-" not in last_tok[:-1]
        and right
        and right[0].islower()
    ):
        stem = last_tok[:-1].lstrip("([{\"'“‘").lower()
        if stem in _COMPOUND_HYPHEN_PREFIXES:
            return left + right
        return left[:-1] + right
    return left + " " + right


def _clean_joined_lines(lines_text: list[str], preserve_newlines: bool = False) -> str:
    """Reconstruct readable text from PDF lines, repairing soft hyphen wraps."""
    if preserve_newlines:
        cleaned = [ln.strip() for ln in lines_text if ln.strip()]
        return "\n".join(cleaned)

    cleaned = [_PUA_ICON_RE.sub("", ln).strip() for ln in lines_text if _PUA_ICON_RE.sub("", ln).strip()]
    if not cleaned:
        return ""

    out = cleaned[0]
    for nxt in cleaned[1:]:
        out = _join_hyphenated_wrap(out, nxt)
    return re.sub(r"[ \t]{2,}", " ", out).strip()


def _format_table_markdown(rows: list[list[str]]) -> str:
    """Serialize extracted table rows into clean Markdown pipe-table text."""
    if not rows:
        return ""
    col_count = max(len(r) for r in rows)
    normalized_rows: list[list[str]] = []
    for row in rows:
        padded = list(row) + [""] * (col_count - len(row))
        cleaned_cells = [
            re.sub(r"\s+", " ", str(cell or "")).replace("|", "\\|").strip()
            for cell in padded
        ]
        normalized_rows.append(cleaned_cells)

    lines = ["| " + " | ".join(normalized_rows[0]) + " |"]
    lines.append("| " + " | ".join(["---"] * col_count) + " |")
    for row in normalized_rows[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


_CHAPTER_HEADING_RE = re.compile(
    r"^\s*(?:(?:chapter|ch\.?)\s+(?:\d+|[IVXLCDM]+|one|two|three|four|five|six|seven|eight|nine|ten)\b|"
    r"(?:part|unit|module)\s+(?:\d+|[IVXLCDM]+)\b|"
    r"appendix\s+[A-Z0-9]\b)",
    re.IGNORECASE,
)

_NUMBERED_TOP_SECTION_RE = re.compile(
    r"^\s*(\d{1,2})(?:\.)?\s+([A-Z][A-Za-z0-9\s,:\-\(\)&/']{2,90})$"
)

_TOC_LEADER_RE = re.compile(r"\.{3,}\s*\d+\s*$")


def _derive_chapters_from_toc(
    toc: list[list[Any]],
    page_count: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Convert PyMuPDF TOC entries (`get_toc(simple=False)`) into chapter specs + detection info."""
    if not toc:
        return [], {}

    valid_entries = [
        entry for entry in toc
        if len(entry) >= 3 and isinstance(entry[2], (int, float)) and 1 <= int(entry[2]) <= page_count
    ]
    if not valid_entries:
        return [], {}

    # Choose level-1 entries unless there is only 1 root bookmark with >= 2 level-2 children
    level1 = [entry for entry in valid_entries if int(entry[0]) == 1]
    level2 = [entry for entry in valid_entries if int(entry[0]) == 2]
    if len(level1) <= 1 and len(level2) >= 2:
        chosen = level2
        chosen_level = 2
    elif level1:
        chosen = level1
        chosen_level = 1
    else:
        min_lvl = min(int(e[0]) for e in valid_entries)
        chosen = [e for e in valid_entries if int(e[0]) == min_lvl]
        chosen_level = min_lvl

    # Preserve document order while tracking any same-page TOC collisions
    filtered: list[dict[str, Any]] = []
    same_page_notes: list[str] = []
    seen_pages: dict[int, str] = {}

    for entry in chosen:
        title = re.sub(r"\s+", " ", str(entry[1] or "")).strip() or "Untitled Section"
        start_p = max(1, min(page_count, int(entry[2])))
        lvl = max(1, int(entry[0]))
        dest_y: float | None = None
        dest_kind: int | None = None
        if len(entry) >= 4 and isinstance(entry[3], dict):
            dest_kind = entry[3].get("kind")
            to_pt = entry[3].get("to")
            if to_pt is not None and hasattr(to_pt, "y"):
                dest_y = float(to_pt.y)
        if start_p in seen_pages:
            same_page_notes.append(
                f"Page {start_p}: secondary TOC entry {title!r} shares start page with {seen_pages[start_p]!r}"
            )
            continue
        seen_pages[start_p] = title
        filtered.append(
            {
                "title": title,
                "start_page": start_p,
                "heading_level": lvl,
                "dest_y": dest_y,
                "dest_kind": dest_kind,
            }
        )

    filtered.sort(key=lambda item: item["start_page"])
    if not filtered:
        return [], {}

    chapters: list[dict[str, Any]] = []
    has_frontmatter = False
    if filtered[0]["start_page"] > 1:
        has_frontmatter = True
        fm_end = filtered[0]["start_page"] - 1
        chapters.append(
            {
                "chapter_id": "ch_000",
                "title": "Front Matter",
                "order_index": 0,
                "start_page": 1,
                "end_page": fm_end,
                "page_count": fm_end,
                "detection_source": "toc",
                "confidence": 0.95,
                "heading_level": chosen_level,
                "metadata": {"is_frontmatter": True},
            }
        )

    base_idx = len(chapters)
    for idx, item in enumerate(filtered):
        start_p = item["start_page"]
        end_p = max(start_p, filtered[idx + 1]["start_page"] - 1) if idx + 1 < len(filtered) else page_count
        ch_meta: dict[str, Any] = {}
        if item.get("dest_y") is not None:
            ch_meta["dest_y"] = round(float(item["dest_y"]), 2)
        if item.get("dest_kind") is not None:
            ch_meta["dest_kind"] = int(item["dest_kind"])
        page_notes = [n for n in same_page_notes if n.startswith(f"Page {start_p}:")]
        if page_notes:
            ch_meta["ambiguity_notes"] = page_notes
        chapters.append(
            {
                "chapter_id": f"ch_{idx + 1:03d}",
                "title": item["title"],
                "order_index": base_idx + idx,
                "start_page": start_p,
                "end_page": end_p,
                "page_count": max(1, end_p - start_p + 1),
                "detection_source": "toc",
                "confidence": 0.95,
                "heading_level": item["heading_level"],
                "metadata": ch_meta,
            }
        )

    detection_info = {
        "source": "toc",
        "confidence": 0.95,
        "chapter_count": len(chapters),
        "toc_level_used": chosen_level,
        "has_frontmatter": has_frontmatter,
        "ambiguity_notes": same_page_notes,
    }
    return chapters, detection_info


def _detect_chapters_heuristic(
    doc: fitz.Document,
    page_count: int,
    doc_title: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fallback chapter detection via heading patterns and font hierarchy when PDF has no outline."""
    # Sample font sizes across up to 30 evenly spaced pages to estimate body median font size fast
    sample_step = max(1, page_count // 30)
    sample_pages = list(range(0, page_count, sample_step))
    size_weights: Counter[float] = Counter()
    for p_idx in sample_pages:
        pdict = doc[p_idx].get_text("dict")
        for blk in pdict.get("blocks", []):
            if blk.get("type") != 0:
                continue
            for ln in blk.get("lines", []):
                for sp in ln.get("spans", []):
                    txt = str(sp.get("text", "")).strip()
                    if txt:
                        sz = round(float(sp.get("size", 10.0)) * 2.0) / 2.0
                        if 5.0 <= sz <= 40.0:
                            size_weights[sz] += len(txt)
    body_sz = 10.0
    if size_weights:
        total_w = sum(size_weights.values())
        cum = 0
        for sz, w in sorted(size_weights.items()):
            cum += w
            if cum >= total_w / 2.0:
                body_sz = sz
                break

    pattern_hits: list[dict[str, Any]] = []
    font_hits: list[dict[str, Any]] = []
    seen_pattern_pages: set[int] = set()
    seen_font_pages: set[int] = set()

    for p_idx in range(page_count):
        page_num = p_idx + 1
        page = doc[p_idx]
        ph = float(page.rect.height)
        pdict = page.get_text("dict")
        raw_page_blks: list[tuple[list[float], str, float, bool]] = []
        for blk in pdict.get("blocks", []):
            if blk.get("type") != 0:
                continue
            b = [float(v) for v in blk.get("bbox", [0, 0, 0, 0])]
            # Ignore running margins/footers
            if b[3] <= ph * 0.07 or b[1] >= ph * 0.91:
                continue
            lines_txt: list[str] = []
            chars = 0
            bold_chars = 0
            w_sz = 0.0
            for ln in blk.get("lines", []):
                parts = []
                for sp in ln.get("spans", []):
                    t = str(sp.get("text", ""))
                    parts.append(t)
                    nt = len(t.strip())
                    if nt > 0:
                        chars += nt
                        sz = float(sp.get("size", body_sz))
                        w_sz += sz * nt
                        flags = int(sp.get("flags", 0))
                        fname = str(sp.get("font", "")).lower()
                        if (flags & 16) or ("bold" in fname) or ("black" in fname):
                            bold_chars += nt
                lines_txt.append("".join(parts))
            if chars == 0:
                continue
            text = _clean_joined_lines(lines_txt)
            if not text or len(text) > 150 or _TOC_LEADER_RE.search(text):
                continue
            avg_sz = w_sz / chars
            is_bold = (bold_chars / chars) >= 0.60
            raw_page_blks.append((b, text, avg_sz, is_bold))

        raw_page_blks.sort(key=lambda item: (item[0][1], item[0][0]))
        merged_page_blks: list[tuple[list[float], str, float, bool]] = []
        bi = 0
        while bi < len(raw_page_blks):
            b, text, avg_sz, is_bold = raw_page_blks[bi]
            if (
                bi + 1 < len(raw_page_blks)
                and re.fullmatch(r"\d{1,2}", text.strip())
                and b[1] <= ph * 0.25
            ):
                nb, ntext, navg_sz, nis_bold = raw_page_blks[bi + 1]
                if (
                    0.0 <= (nb[1] - b[3]) <= 18.0
                    and abs(nb[0] - b[0]) <= 12.0
                    and navg_sz >= body_sz * 1.35
                    and not ntext.endswith(".")
                ):
                    merged_page_blks.append((nb, f"{text.strip()} {ntext}", navg_sz, nis_bold))
                    bi += 2
                    continue
            merged_page_blks.append((b, text, avg_sz, is_bold))
            bi += 1

        for b, text, avg_sz, is_bold in merged_page_blks:
            # Strong explicit Chapter/Part/Appendix pattern
            if _CHAPTER_HEADING_RE.match(text) and (avg_sz >= body_sz * 1.05 or is_bold):
                if page_num not in seen_pattern_pages:
                    seen_pattern_pages.add(page_num)
                    pattern_hits.append(
                        {"title": text, "start_page": page_num, "avg_sz": avg_sz, "kind": "explicit"}
                    )
                continue

            # Top-level numbered section heading with distinctly larger font
            if (
                _NUMBERED_TOP_SECTION_RE.match(text)
                and not text.endswith(".")
                and avg_sz >= body_sz * 1.22
                and (is_bold or avg_sz >= body_sz * 1.35)
            ):
                if page_num not in seen_pattern_pages:
                    seen_pattern_pages.add(page_num)
                    pattern_hits.append(
                        {"title": text, "start_page": page_num, "avg_sz": avg_sz, "kind": "numbered"}
                    )
                continue

            # Large top-of-page heading hierarchy candidate
            if (
                avg_sz >= body_sz * 1.45
                and b[1] <= ph * 0.40
                and 4 <= len(text) <= 120
                and not text.endswith(".")
                and not text.isdigit()
            ):
                if page_num not in seen_font_pages:
                    seen_font_pages.add(page_num)
                    font_hits.append({"title": text, "start_page": page_num, "avg_sz": avg_sz})

    def _build_from_hits(
        hits: list[dict[str, Any]],
        source: str,
        confidence: float,
        notes: list[str],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        hits_sorted = sorted(hits, key=lambda h: h["start_page"])
        chapters: list[dict[str, Any]] = []
        has_fm = False
        if hits_sorted[0]["start_page"] > 1:
            has_fm = True
            fm_end = hits_sorted[0]["start_page"] - 1
            chapters.append(
                {
                    "chapter_id": "ch_000",
                    "title": "Front Matter",
                    "order_index": 0,
                    "start_page": 1,
                    "end_page": fm_end,
                    "page_count": fm_end,
                    "detection_source": source,
                    "confidence": confidence,
                    "heading_level": 1,
                    "metadata": {"is_frontmatter": True},
                }
            )
        base_idx = len(chapters)
        for idx, h in enumerate(hits_sorted):
            sp = h["start_page"]
            ep = max(sp, hits_sorted[idx + 1]["start_page"] - 1) if idx + 1 < len(hits_sorted) else page_count
            chapters.append(
                {
                    "chapter_id": f"ch_{idx + 1:03d}",
                    "title": h["title"],
                    "order_index": base_idx + idx,
                    "start_page": sp,
                    "end_page": ep,
                    "page_count": max(1, ep - sp + 1),
                    "detection_source": source,
                    "confidence": confidence,
                    "heading_level": 1,
                    "metadata": {"detected_font_size": round(h["avg_sz"], 2)},
                }
            )
        return chapters, {
            "source": source,
            "confidence": confidence,
            "chapter_count": len(chapters),
            "has_frontmatter": has_fm,
            "ambiguity_notes": notes,
        }

    explicit_hits = [h for h in pattern_hits if h["kind"] == "explicit"]
    if len(explicit_hits) >= 2:
        return _build_from_hits(explicit_hits, "heading_pattern", 0.85, [])
    if len(pattern_hits) >= 2:
        return _build_from_hits(
            pattern_hits,
            "heading_pattern",
            0.78,
            ["Chapters inferred from numbered section headings (no PDF outline present)"],
        )
    if len(font_hits) >= 2:
        return _build_from_hits(
            font_hits,
            "font_hierarchy",
            0.68,
            ["Chapters inferred from large top-of-page heading font sizes (no PDF outline present)"],
        )

    # Single-chapter fallback
    single_title = doc_title.strip() or "Document"
    return [
        {
            "chapter_id": "ch_001",
            "title": single_title,
            "order_index": 0,
            "start_page": 1,
            "end_page": page_count,
            "page_count": page_count,
            "detection_source": "fallback_single",
            "confidence": 0.50,
            "heading_level": 1,
            "metadata": {"reason": "No PDF outline or multi-chapter heading hierarchy detected"},
        }
    ], {
        "source": "fallback_single",
        "confidence": 0.50,
        "chapter_count": 1,
        "has_frontmatter": False,
        "ambiguity_notes": ["Single-chapter fallback: no PDF outline or multi-chapter headings detected"],
    }


def _merge_multiline_heading_items(
    items: list[dict[str, Any]],
    body_font_size: float,
    toc_titles_lower: list[str],
) -> list[dict[str, Any]]:
    """Merge vertically adjacent same-font/size heading lines split into separate PDF blocks.

    Prevents a two-line cover title or wrapped chapter heading (e.g.
    'Foundations of Applied Calculus and' + 'Optimization') from becoming two
    fragmented headings and creating duplicate TOC/bookmark entries.
    """
    if len(items) < 2:
        return items

    ordered = sorted(items, key=lambda it: (round(it["bbox"][1] / 3.0), it["bbox"][0]))
    merged: list[dict[str, Any]] = []

    def _matches_toc(text: str) -> bool:
        tl = text.strip().lower()
        return any(tt and (tt == tl or (len(tt) >= 6 and tt in tl)) for tt in toc_titles_lower)

    for item in ordered:
        if not merged or item.get("is_margin"):
            merged.append(item)
            continue
        prev = merged[-1]
        if prev.get("is_margin") or item.get("kind") != "text" or prev.get("kind") != "text":
            merged.append(item)
            continue

        prev_sz = float(prev.get("avg_font_size", body_font_size))
        cur_sz = float(item.get("avg_font_size", body_font_size))
        both_large_heading = prev_sz >= body_font_size * 1.18 and cur_sz >= body_font_size * 1.18
        same_style = abs(prev_sz - cur_sz) <= 0.8 and bool(prev.get("is_bold")) == bool(item.get("is_bold"))
        pb = prev["bbox"]
        cb = item["bbox"]
        v_gap = float(cb[1]) - float(pb[3])
        tight_vertical = -3.0 <= v_gap <= max(14.0, prev_sz * 0.85)
        h_overlap = min(float(pb[2]), float(cb[2])) - max(float(pb[0]), float(cb[0]))
        p_cx = (float(pb[0]) + float(pb[2])) / 2.0
        c_cx = (float(cb[0]) + float(cb[2])) / 2.0
        same_column = h_overlap > 0.0 or abs(float(pb[0]) - float(cb[0])) <= 24.0 or abs(p_cx - c_cx) <= 36.0
        combined = f"{prev['text'].strip()} {item['text'].strip()}".strip()

        if (
            both_large_heading
            and same_style
            and tight_vertical
            and same_column
            and len(combined) <= 240
            and not _matches_toc(prev["text"])
            and not _matches_toc(item["text"])
            and not prev["text"].strip().endswith(".")
        ):
            prev["bbox"] = [min(pb[0], cb[0]), min(pb[1], cb[1]), max(pb[2], cb[2]), max(pb[3], cb[3])]
            prev["text"] = combined
            # Combine raw lines so downstream analysis sees both lines
            if isinstance(prev.get("raw_block"), dict) and isinstance(item.get("raw_block"), dict):
                prev_lines = list(prev["raw_block"].get("lines") or [])
                cur_lines = list(item["raw_block"].get("lines") or [])
                prev["raw_block"] = dict(prev["raw_block"], lines=prev_lines + cur_lines, bbox=prev["bbox"])
            continue

        merged.append(item)
    return merged


_METRIC_ONLY_RE = re.compile(
    r"^\s*(?:[$€£¥]?\d[\d.,]*(?:\s*[MBKTkm%])?(?:\s*/\s*[$€£¥]?\d[\d.,]*(?:\s*[MBKTkm%])?)?)\s*$"
)
_DARK_BULLET_DOT_MAX = 8.5


def _spans_in_rect(
    pdict: dict[str, Any],
    rect: list[float],
    *,
    pad_x: float = 2.0,
    pad_y: float = 1.5,
) -> list[dict[str, Any]]:
    """Return raw PyMuPDF line dicts whose geometric center lies inside `rect`."""
    rx0, ry0, rx1, ry1 = rect[0] - pad_x, rect[1] - pad_y, rect[2] + pad_x, rect[3] + pad_y
    out: list[dict[str, Any]] = []
    for blk in pdict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            lb = ln.get("bbox")
            if not lb or len(lb) != 4:
                continue
            cx = (float(lb[0]) + float(lb[2])) / 2.0
            cy = (float(lb[1]) + float(lb[3])) / 2.0
            if rx0 <= cx <= rx1 and ry0 <= cy <= ry1:
                txt = "".join(str(sp.get("text", "")) for sp in ln.get("spans", []))
                if txt.strip():
                    out.append(ln)
    return out


def _detect_code_box_rects(
    page_drawings: list[dict[str, Any]],
    pdict: dict[str, Any],
    page_width: float,
    table_bboxes: list[list[float]],
) -> list[list[float]]:
    """Detect code-block background rectangles so image extraction never crops them as figures."""
    rects: list[list[float]] = []
    for d in page_drawings:
        r = d.get("rect")
        fill = d.get("fill")
        if r is None or fill is None:
            continue
        rw = float(r.x1) - float(r.x0)
        rh = float(r.y1) - float(r.y0)
        if rw < page_width * 0.45 or rh < 24.0:
            continue
        cand = [float(r.x0), float(r.y0), float(r.x1), float(r.y1)]
        if any(_bbox_overlap_ratio(cand, tb) >= 0.40 for tb in table_bboxes):
            continue
        is_dark = sum(float(v) for v in fill[:3]) < 0.75
        lines = _spans_in_rect(pdict, cand)
        if not lines:
            continue
        if not is_dark:
            # Light fill qualifies as code box only if strongly monospace
            m_ch = 0
            t_ch = 0
            for ln in lines:
                for sp in ln.get("spans", []):
                    st = str(sp.get("text", "")).strip()
                    if not st:
                        continue
                    t_ch += len(st)
                    if _MONOSPACE_FONT_RE.search(str(sp.get("font", ""))):
                        m_ch += len(st)
            if t_ch == 0 or (m_ch / t_ch) < 0.65 or len(lines) < 2:
                continue
        if not any(_bbox_overlap_ratio(cand, prev) >= 0.60 for prev in rects):
            rects.append(cand)
    return rects


def _detect_horizontal_rule_tables(
    page_drawings: list[dict[str, Any]],
    pdict: dict[str, Any],
    page_width: float,
    exclude_bboxes: list[list[float]],
) -> list[dict[str, Any]]:
    """Detect borderless modern tables defined by segmented horizontal rules."""
    h_segs: list[tuple[float, float, float]] = []
    for d in page_drawings:
        r = d.get("rect")
        if r is None:
            continue
        fill = d.get("fill")
        color = d.get("color")
        if fill is None and color is None:
            continue
        if fill is not None and all(float(v) >= 0.99 for v in fill[:3]) and color is None:
            continue
        rw = float(r.x1) - float(r.x0)
        rh = float(r.y1) - float(r.y0)
        if 0.0 < rh <= 3.2 and rw >= 20.0:
            y_mid = (float(r.y0) + float(r.y1)) / 2.0
            h_segs.append((float(r.x0), float(r.x1), y_mid))

    if not h_segs:
        return []

    h_segs.sort(key=lambda s: (s[2], s[0]))
    y_bands: list[list[tuple[float, float, float]]] = []
    for seg in h_segs:
        if not y_bands or abs(seg[2] - y_bands[-1][0][2]) > 2.2:
            y_bands.append([seg])
        else:
            y_bands[-1].append(seg)

    rule_rows: list[tuple[float, list[float]]] = []
    for band in y_bands:
        band.sort(key=lambda s: (s[0], s[1]))
        # Keep maximal contiguous column-rule chains
        runs: list[list[tuple[float, float, float]]] = [[band[0]]]
        for seg in band[1:]:
            prev = runs[-1][-1]
            if abs(seg[0] - prev[0]) < 2.0 and abs(seg[1] - prev[1]) < 2.0:
                continue
            if seg[0] - prev[1] <= 5.5:
                runs[-1].append(seg)
            else:
                runs.append([seg])
        for run in runs:
            if len(run) >= 2 and (run[-1][1] - run[0][0]) >= page_width * 0.45:
                y_avg = sum(s[2] for s in run) / len(run)
                col_xs = [run[0][0]] + [s[1] for s in run]
                rule_rows.append((y_avg, col_xs))

    if len(rule_rows) < 3:
        return []

    rule_rows.sort(key=lambda rr: rr[0])
    clusters: list[list[tuple[float, list[float]]]] = []
    for rr in rule_rows:
        y_cur, cols_cur = rr
        placed = False
        for cl in reversed(clusters):
            y_prev, cols_prev = cl[-1]
            dy = y_cur - y_prev
            if (
                12.0 <= dy <= 115.0
                and len(cols_cur) == len(cols_prev)
                and max(abs(a - b) for a, b in zip(cols_cur, cols_prev)) <= 8.0
            ):
                cl.append(rr)
                placed = True
                break
        if not placed:
            clusters.append([rr])

    tables_out: list[dict[str, Any]] = []
    for cl in clusters:
        if len(cl) < 3:
            continue
        ys = [rr[0] for rr in cl]
        ncols = len(cl[0][1]) - 1
        col_xs = [
            sorted(rr[1][c] for rr in cl)[len(cl) // 2]
            for c in range(ncols + 1)
        ]
        avg_dy = (ys[-1] - ys[0]) / max(1, len(ys) - 1)
        header_h = min(30.0, max(18.0, avg_dy * 0.85))
        header_top = ys[0] - header_h
        tbl_bbox = [col_xs[0], header_top, col_xs[-1], ys[-1]]
        if any(_bbox_overlap_ratio(tbl_bbox, eb) >= 0.40 for eb in exclude_bboxes):
            continue

        row_bands = [(header_top, ys[0])] + [(ys[r], ys[r + 1]) for r in range(len(ys) - 1)]
        grid_lines: list[list[list[tuple[float, float, float, str]]]] = [
            [[] for _ in range(ncols)] for _ in row_bands
        ]
        for blk in pdict.get("blocks", []):
            if blk.get("type") != 0:
                continue
            for ln in blk.get("lines", []):
                for sp in ln.get("spans", []):
                    st = str(sp.get("text", ""))
                    if not st.strip():
                        continue
                    sb = sp.get("bbox")
                    if not sb or len(sb) != 4:
                        continue
                    sx = (float(sb[0]) + float(sb[2])) / 2.0
                    sy = (float(sb[1]) + float(sb[3])) / 2.0
                    r_hit = next(
                        (ri for ri, (ry0, ry1) in enumerate(row_bands) if ry0 - 1.5 <= sy <= ry1 + 1.5),
                        None,
                    )
                    c_hit = next(
                        (
                            ci
                            for ci in range(ncols)
                            if col_xs[ci] - 2.5 <= sx <= col_xs[ci + 1] + 2.5
                        ),
                        None,
                    )
                    if r_hit is not None and c_hit is not None:
                        grid_lines[r_hit][c_hit].append(
                            (float(sb[1]), float(sb[0]), float(sb[2]), st)
                        )

        rows_text: list[list[str]] = []
        for r_cells in grid_lines:
            row_strs: list[str] = []
            for sp_items in r_cells:
                if not sp_items:
                    row_strs.append("")
                    continue
                sp_items.sort(key=lambda t: (round(t[0] / 3.5), t[1]))
                parts: list[str] = []
                prev_y0: float | None = None
                prev_x1: float | None = None
                prev_tail = ""
                for sy0, sx0, sx1, st in sp_items:
                    if prev_y0 is not None:
                        new_line = abs(sy0 - prev_y0) > 3.5
                        horiz_gap = (not new_line) and prev_x1 is not None and (sx0 - prev_x1) >= 1.4
                        if (new_line or horiz_gap) and not prev_tail.endswith((" ", "-")) and not st.startswith((" ", ",", ".", ":", ";", ")", "]")):
                            parts.append(" ")
                    parts.append(st)
                    prev_y0 = sy0
                    prev_x1 = sx1
                    prev_tail = st
                cell_str = re.sub(r"[ \t]+", " ", "".join(parts)).strip()
                row_strs.append(cell_str)
            rows_text.append(row_strs)

        nonempty_hdr = sum(1 for c in rows_text[0] if c)
        total_cells = len(rows_text) * ncols
        nonempty_total = sum(1 for row in rows_text for c in row if c)
        if nonempty_hdr < 2 or (nonempty_total / max(1, total_cells)) < 0.35:
            continue

        md_text = _format_table_markdown(rows_text)
        if not md_text:
            continue
        tables_out.append(
            {
                "kind": "table",
                "bbox": [round(v, 2) for v in tbl_bbox],
                "source_text": md_text,
                "rows": rows_text,
                "row_count": len(rows_text),
                "col_count": ncols,
                "math_cell_assets": {},
            }
        )
    return tables_out


def _table_cell_needs_native_math(
    page: fitz.Page,
    cell_rect: list[float],
    cell_text: str,
    *,
    is_header: bool = False,
) -> bool:
    """Return True if a PDF table cell contains a formula/derivative that should render as native Typst math."""
    txt = (cell_text or "").strip()
    if not txt:
        return False
    prose_words = [
        w for w in re.findall(r"\b[A-Za-z]{3,}\b", txt)
        if w.lower() not in {"diag", "sum", "max", "min", "log", "ln", "exp", "sin", "cos"}
    ]
    if len(prose_words) >= 3:
        return False
    if is_header and prose_words:
        return False
    if txt in {"+", "−", "-", "⊗", "⊘", "⊕"}:
        return True
    has_math_sym = bool(re.search(r"[∂∇∑∏∫⊗⊘⊕=]|frac|diag\(", txt))
    is_cmplx, _ = cell_has_complex_math(page, cell_rect)
    return bool(is_cmplx or has_math_sym)


def _detect_whitespace_tables(
    page: fitz.Page,
    pdict: dict[str, Any],
    page_drawings: list[dict[str, Any]],
    page_width: float,
    page_height: float,
    body_font_size: float,
    exclude_bboxes: list[list[float]],
    prefiltered_hbars: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Detect borderless / whitespace-aligned tables (bold header columns & compact aligned grids)."""
    hbars = prefiltered_hbars if prefiltered_hbars is not None else filter_fraction_bar_drawings(page_drawings)

    # Collect raw spans excluding margins, existing tables, and tall CMEX matrix zones
    cmex_boxes: list[list[float]] = []
    raw_spans: list[dict[str, Any]] = []
    for blk in pdict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        bb = blk.get("bbox")
        if bb and len(bb) == 4 and any(_bbox_overlap_ratio([float(v) for v in bb], eb) >= 0.45 for eb in exclude_bboxes):
            continue
        for ln in blk.get("lines", []):
            for sp in ln.get("spans", []):
                txt = str(sp.get("text", ""))
                if not txt.strip():
                    continue
                sb = sp.get("bbox")
                if not sb or len(sb) != 4:
                    continue
                x0, y0, x1, y1 = float(sb[0]), float(sb[1]), float(sb[2]), float(sb[3])
                if y1 <= page_height * 0.075 or y0 >= page_height * 0.90:
                    continue
                if any(eb[0] - 2 <= (x0 + x1) / 2 <= eb[2] + 2 and eb[1] - 2 <= (y0 + y1) / 2 <= eb[3] + 2 for eb in exclude_bboxes):
                    continue
                fn = str(sp.get("font", ""))
                if "CMEX" in fn:
                    cmex_boxes.append([0.0, y0 - 12.0, page_width, y1 + 48.0])
                sz = float(sp.get("size", body_font_size) or body_font_size)
                flags = int(sp.get("flags", 0) or 0)
                orig = sp.get("origin")
                oy = float(orig[1]) if (orig and len(orig) >= 2) else y1
                is_bold = bool((flags & 16) or ("bold" in fn.lower()) or ("cmbx" in fn.lower()))
                raw_spans.append(
                    {
                        "x0": x0,
                        "y0": y0,
                        "x1": x1,
                        "y1": y1,
                        "oy": oy,
                        "size": sz,
                        "font": fn,
                        "is_bold": is_bold,
                        "text": txt,
                    }
                )

    if len(raw_spans) < 6:
        return []

    # Group spans into horizontal baseline lines for header scanning
    vis_lines: list[dict[str, Any]] = []
    for sp in sorted(raw_spans, key=lambda s: (round(s["oy"], 1), round(s["x0"], 1))):
        if not vis_lines or abs(sp["oy"] - vis_lines[-1]["oy"]) > 3.5:
            vis_lines.append({"oy": sp["oy"], "y0": sp["y0"], "y1": sp["y1"], "spans": [sp]})
        else:
            ln = vis_lines[-1]
            ln["spans"].append(sp)
            ln["y0"] = min(ln["y0"], sp["y0"])
            ln["y1"] = max(ln["y1"], sp["y1"])

    def _split_line_clusters(spans: list[dict[str, Any]], gap_thresh: float = 8.5) -> list[dict[str, Any]]:
        ordered = sorted(spans, key=lambda s: s["x0"])
        groups: list[list[dict[str, Any]]] = [[ordered[0]]]
        for s in ordered[1:]:
            prev_x1 = max(p["x1"] for p in groups[-1])
            if s["x0"] - prev_x1 >= gap_thresh:
                groups.append([s])
            else:
                groups[-1].append(s)
        out = []
        for g in groups:
            parts: list[str] = []
            prev_gx1: float | None = None
            prev_gtail = ""
            for p in g:
                pt = p["text"]
                if prev_gx1 is not None and (p["x0"] - prev_gx1) >= 1.5:
                    if not prev_gtail.endswith((" ", "-", "(")) and not pt.startswith((" ", ",", ".", ":", ";", ")", "]")):
                        parts.append(" ")
                parts.append(pt)
                prev_gx1 = max(prev_gx1 or p["x1"], p["x1"])
                prev_gtail = pt
            txt = re.sub(r"\s+", " ", "".join(parts)).strip()
            tot_c = sum(len(p["text"].strip()) for p in g)
            bold_c = sum(len(p["text"].strip()) for p in g if p["is_bold"])
            out.append(
                {
                    "x0": min(p["x0"] for p in g),
                    "x1": max(p["x1"] for p in g),
                    "text": txt,
                    "is_bold": (bold_c / max(1, tot_c)) >= 0.60,
                    "bold_chars": bold_c,
                    "tot_chars": tot_c,
                    "max_size": max(p["size"] for p in g),
                }
            )
        return [c for c in out if c["text"]]

    tables_out: list[dict[str, Any]] = []
    consumed_spans_boxes: list[list[float]] = [list(b) for b in exclude_bboxes]

    def _in_consumed_local(sp: dict[str, Any]) -> bool:
        cx = (sp["x0"] + sp["x1"]) / 2.0
        cy = (sp["y0"] + sp["y1"]) / 2.0
        return any(eb[0] - 2 <= cx <= eb[2] + 2 and eb[1] - 2 <= cy <= eb[3] + 2 for eb in consumed_spans_boxes)

    def _in_cmex_zone(sp: dict[str, Any]) -> bool:
        cx = (sp["x0"] + sp["x1"]) / 2.0
        cy = (sp["y0"] + sp["y1"]) / 2.0
        return any(cb[0] <= cx <= cb[2] and cb[1] <= cy <= cb[3] for cb in cmex_boxes)

    # --- Path A: Bold Multi-Column Header Anchored Borderless Tables ---
    li = 0
    while li < len(vis_lines):
        ln = vis_lines[li]
        if any(_in_consumed_local(s) for s in ln["spans"]):
            li += 1
            continue
        clusters = _split_line_clusters(ln["spans"], gap_thresh=8.5)
        tot_chars = sum(c["tot_chars"] for c in clusters)
        bold_chars = sum(c["bold_chars"] for c in clusters)
        max_sz = max((c["max_size"] for c in clusters), default=body_font_size)
        hdr_text = " ".join(c["text"] for c in clusters)

        is_cand_header = (
            2 <= len(clusters) <= 6
            and (bold_chars / max(1, tot_chars)) >= 0.65
            and max_sz <= body_font_size * 1.25
            and not re.match(r"^\d+(?:\.\d+)*\s+[A-Z]", hdr_text)
        )
        if not is_cand_header:
            li += 1
            continue

        # Merge an aligned second header line (e.g., "with respect to x" under "Scalar derivative notation")
        hdr_y0 = ln["y0"]
        hdr_y1 = ln["y1"]
        col_anchors = [[c["x0"], c["x1"], [c["text"]]] for c in clusters]
        next_li = li + 1
        if next_li < len(vis_lines):
            nxt = vis_lines[next_li]
            dy_hdr = nxt["y0"] - hdr_y1
            if 0.0 < dy_hdr <= body_font_size * 0.85:
                nxt_clusters = _split_line_clusters(nxt["spans"], gap_thresh=8.5)
                nxt_tot = sum(c["tot_chars"] for c in nxt_clusters)
                nxt_bold = sum(c["bold_chars"] for c in nxt_clusters)
                # Ensure all continuation clusters stay inside existing column ranges (no bridging)
                if nxt_clusters and (nxt_bold / max(1, nxt_tot)) >= 0.65:
                    all_fit = True
                    mapped: list[tuple[int, dict[str, Any]]] = []
                    for nc in nxt_clusters:
                        hits = [
                            ci for ci, (ax0, ax1, _) in enumerate(col_anchors)
                            if nc["x0"] >= ax0 - 6.0 and (ci + 1 == len(col_anchors) or nc["x1"] <= col_anchors[ci + 1][0] - 4.0)
                        ]
                        if len(hits) == 1:
                            mapped.append((hits[0], nc))
                        else:
                            all_fit = False
                            break
                    if all_fit and mapped:
                        hdr_y1 = max(hdr_y1, nxt["y1"])
                        for ci, nc in mapped:
                            col_anchors[ci][0] = min(col_anchors[ci][0], nc["x0"])
                            col_anchors[ci][1] = max(col_anchors[ci][1], nc["x1"])
                            col_anchors[ci][2].append(nc["text"])
                        next_li += 1

        ncols = len(col_anchors)
        splits = [col_anchors[k + 1][0] - 6.0 for k in range(ncols - 1)]

        # Collect data spans below header until prose / heading / next table / blank gap
        data_spans: list[dict[str, Any]] = []
        last_y1 = hdr_y1
        scan_y_limit = page_height * 0.90
        # Build quick line list below header bottom
        tail_lines = [vl for vl in vis_lines[next_li:] if vl["y0"] > hdr_y1 + 0.5]
        for tl in tail_lines:
            if tl["y0"] >= scan_y_limit:
                break
            gap = tl["y0"] - last_y1
            if gap > body_font_size * 2.8:
                break
            tl_text_sp = _split_line_clusters(tl["spans"], gap_thresh=999.0)
            tl_text = tl_text_sp[0]["text"] if tl_text_sp else ""
            tl_max_sz = max(s["size"] for s in tl["spans"])
            tl_bold_ratio = sum(len(s["text"].strip()) for s in tl["spans"] if s["is_bold"]) / max(
                1, sum(len(s["text"].strip()) for s in tl["spans"])
            )
            # Stop on major section heading
            if (tl_max_sz >= body_font_size * 1.15 and tl_bold_ratio >= 0.65) or re.match(
                r"^\d+(?:\.\d+)+\s+[A-Z]", tl_text
            ) or re.match(r"^\d+\s+[A-Z][a-z]", tl_text):
                break
            # Stop on a subsequent multi-column bold table header
            tl_clusters = _split_line_clusters(tl["spans"], gap_thresh=8.5)
            if (
                2 <= len(tl_clusters) <= 6
                and (sum(c["bold_chars"] for c in tl_clusters) / max(1, sum(c["tot_chars"] for c in tl_clusters))) >= 0.70
                and tl["spans"]
                and not any("CMMI" in s["font"] for s in tl["spans"][:1])
                and tl["y0"] - last_y1 >= body_font_size * 0.85
            ):
                # Distinguish a second table header (e.g. 'Op Partial...') from bold row labels (e.g. 'Power Rule x^n ...')
                has_formula_col = any(
                    re.search(r"[=∂∑]|CMMI|CMSY", " ".join(s["font"] + s["text"] for s in tl["spans"] if s["x0"] >= c["x0"] - 2 and s["x1"] <= c["x1"] + 2))
                    for c in tl_clusters[1:]
                )
                if not has_formula_col:
                    break
            # Stop on continuous full-width prose crossing column dividers
            prose_w_cnt = sum(
                1 for w in re.findall(r"\b[A-Za-z]{3,}\b", tl_text)
                if w.lower() not in {"diag", "sum", "max", "min", "log", "ln", "exp", "let", "rule"}
            )
            tl_width = max(s["x1"] for s in tl["spans"]) - min(s["x0"] for s in tl["spans"])
            is_continuous_prose = len(tl_clusters) == 1 and prose_w_cnt >= 5 and tl_width >= page_width * 0.35
            crosses_split = is_continuous_prose or any(
                s["x0"] < sp_x - 4.0 and s["x1"] > sp_x + 4.0 and len(re.findall(r"[A-Za-z]{3,}", s["text"])) >= 2
                for s in tl["spans"]
                for sp_x in splits
            ) or any(
                c["x0"] < sp_x - 8.0 and c["x1"] > sp_x + 8.0 and len(re.findall(r"\b[A-Za-z]{3,}\b", c["text"])) >= 4
                for c in tl_clusters
                for sp_x in splits
            )
            if prose_w_cnt >= 5 and crosses_split:
                break
            # Never absorb tall CMEX bracket matrix blocks into a whitespace table
            if any("CMEX" in s["font"] for s in tl["spans"]):
                break

            data_spans.extend(tl["spans"])
            last_y1 = max(last_y1, tl["y1"])

        if not data_spans:
            li += 1
            continue

        # Refine each column split to sit cleanly in empty whitespace if possible
        for k in range(ncols - 1):
            lo = col_anchors[k][1] - 2.0
            hi = col_anchors[k + 1][0] - 1.5
            if hi > lo + 2.0:
                best_x = splits[k]
                best_hits = sum(1 for s in data_spans if s["x0"] < best_x < s["x1"])
                if best_hits > 0:
                    for step in range(int(lo), int(hi) + 1, 2):
                        hits = sum(1 for s in data_spans if s["x0"] < step < s["x1"])
                        if hits < best_hits:
                            best_hits = hits
                            best_x = float(step)
                splits[k] = best_x

        def _col_for_span(sp: dict[str, Any]) -> int:
            cx = (sp["x0"] + sp["x1"]) / 2.0
            for ci, sx in enumerate(splits):
                if cx < sx:
                    return ci
            return ncols - 1

        # Cluster data_spans into logical rows by main-size anchors (`size >= body_font_size * 0.88`)
        main_sp = [s for s in data_spans if s["size"] >= body_font_size * 0.88]
        anchor_ys: list[float] = []
        for s in sorted(main_sp or data_spans, key=lambda item: item["oy"]):
            if not anchor_ys or abs(s["oy"] - anchor_ys[-1]) >= body_font_size * 0.90:
                anchor_ys.append(s["oy"])
            else:
                anchor_ys[-1] = (anchor_ys[-1] * 0.7) + (s["oy"] * 0.3)

        if not anchor_ys:
            li += 1
            continue

        row_buckets: list[list[list[dict[str, Any]]]] = [
            [[] for _ in range(ncols)] for _ in anchor_ys
        ]
        for s in data_spans:
            ri = min(range(len(anchor_ys)), key=lambda idx: abs(anchor_ys[idx] - s["oy"]))
            ci = _col_for_span(s)
            row_buckets[ri][ci].append(s)

        # Merge wrap-only continuation lines (e.g. Col 0 "Multiplication" / "by constant" on p.5)
        merged_buckets: list[list[list[dict[str, Any]]]] = []
        for ri, rb in enumerate(row_buckets):
            nonempty_cols = [ci for ci, csp in enumerate(rb) if csp]
            if (
                merged_buckets
                and len(nonempty_cols) == 1
                and sum(1 for csp in merged_buckets[-1] if csp) >= 2
                and not any(s["is_bold"] and "∂" in s["text"] for s in rb[nonempty_cols[0]])
                and anchor_ys[ri] - anchor_ys[ri - 1] <= body_font_size * 1.65
            ):
                # Merge into previous row if previous row's col is bold or text continuation
                merged_buckets[-1][nonempty_cols[0]].extend(rb[nonempty_cols[0]])
            else:
                merged_buckets.append(rb)

        # Require at least 1 real data row with >= 2 populated cells
        valid_data_rows = [rb for rb in merged_buckets if sum(1 for csp in rb if csp) >= 2]
        if not valid_data_rows:
            li += 1
            continue

        header_row_strs = [re.sub(r"\s+", " ", " ".join(parts)).strip() for _, _, parts in col_anchors]
        rows_text: list[list[str]] = [header_row_strs]
        math_cell_typst: dict[str, dict[str, str]] = {}
        math_cell_c5a_flags: dict[str, dict[str, Any]] = {}

        # Header optional math cells (normally none, unless pure symbol/formula)
        for ci, (ax0, ax1, _) in enumerate(col_anchors):
            if _table_cell_needs_native_math(page, [ax0, hdr_y0, ax1, hdr_y1], header_row_strs[ci], is_header=True):
                c5a_cell: dict[str, Any] = {}
                ct, cf = reconstruct_region_to_typst_math(
                    page,
                    [ax0 - 1.5, hdr_y0 - 1.5, ax1 + 1.5, hdr_y1 + 1.5],
                    prefiltered_hbars=hbars,
                    body_font_size=body_font_size,
                    block_id=f"tbl_0_{ci}",
                    guard_diagnostics_out=c5a_cell,
                )
                if ct:
                    math_cell_typst[f"0,{ci}"] = {"typst": ct, "fallback_text": cf or header_row_strs[ci]}
                elif c5a_cell.get("intercepted"):
                    math_cell_c5a_flags[f"0,{ci}"] = c5a_cell

        for r_off, rb in enumerate(merged_buckets, start=1):
            row_strs: list[str] = []
            for ci, csp in enumerate(rb):
                if not csp:
                    row_strs.append("")
                    continue
                csp_sorted = sorted(csp, key=lambda s: (round(s["oy"] / 3.5), s["x0"]))
                raw_cell_str = re.sub(r"\s+", " ", "".join(s["text"] for s in csp_sorted)).strip()
                # Check space joins properly
                parts_c: list[str] = []
                p_oy: float | None = None
                p_x1: float | None = None
                p_tail = ""
                for s in csp_sorted:
                    st = s["text"]
                    if p_oy is not None:
                        if abs(s["oy"] - p_oy) > 3.5 or (p_x1 is not None and s["x0"] - p_x1 >= 1.5):
                            if not p_tail.endswith((" ", "-")) and not st.startswith((" ", ",", ".", ":", ";", ")", "]")):
                                parts_c.append(" ")
                    parts_c.append(st)
                    p_oy = s["oy"]
                    p_x1 = s["x1"]
                    p_tail = st
                raw_cell_str = re.sub(r"\s+", " ", "".join(parts_c)).strip()

                cell_rect = [
                    min(s["x0"] for s in csp) - 1.5,
                    min(s["y0"] for s in csp) - 1.5,
                    max(s["x1"] for s in csp) + 1.5,
                    max(s["y1"] for s in csp) + 1.5,
                ]
                if _table_cell_needs_native_math(page, cell_rect, raw_cell_str, is_header=False):
                    # Filter cell-local fraction bars intersecting this cell
                    cell_bars = [
                        hb for hb in hbars
                        if hb.get("rect")
                        and float(hb["rect"].x1) >= cell_rect[0] - 2.0
                        and float(hb["rect"].x0) <= cell_rect[2] + 2.0
                        and cell_rect[1] - 2.0 <= float(hb["rect"].y0) <= cell_rect[3] + 2.0
                    ]
                    c5a_cell_body: dict[str, Any] = {}
                    ct, cf = reconstruct_spans_to_typst_math(
                        [
                            {"text": s["text"], "font": s["font"], "size": s["size"], "bbox": [s["x0"], s["y0"], s["x1"], s["y1"]], "origin": (s["x0"], s["oy"])}
                            for s in csp
                        ],
                        hbars=cell_bars,
                        body_font_size=body_font_size,
                        is_display=False,
                        page=page,
                        region_bbox=cell_rect,
                        block_id=f"tbl_{r_off}_{ci}",
                        guard_diagnostics_out=c5a_cell_body,
                    )
                    if ct:
                        math_cell_typst[f"{r_off},{ci}"] = {"typst": ct, "fallback_text": cf or raw_cell_str}
                        if cf:
                            raw_cell_str = cf
                    elif c5a_cell_body.get("intercepted"):
                        math_cell_c5a_flags[f"{r_off},{ci}"] = c5a_cell_body
                row_strs.append(raw_cell_str)
            rows_text.append(row_strs)

        tbl_bbox = [
            round(min([c[0] for c in col_anchors] + [s["x0"] for s in data_spans]), 2),
            round(hdr_y0, 2),
            round(max([c[1] for c in col_anchors] + [s["x1"] for s in data_spans]), 2),
            round(max(s["y1"] for s in data_spans), 2),
        ]
        md_text = _format_table_markdown(rows_text)
        if md_text:
            tables_out.append(
                {
                    "kind": "table",
                    "bbox": tbl_bbox,
                    "source_text": md_text,
                    "rows": rows_text,
                    "row_count": len(rows_text),
                    "col_count": ncols,
                    "has_header_row": True,
                    "math_cell_assets": {},
                    "math_cell_typst": math_cell_typst,
                    "math_cell_c5a_flags": math_cell_c5a_flags,
                }
            )
            consumed_spans_boxes.append(tbl_bbox)
            li = next((idx for idx, vl in enumerate(vis_lines) if vl["y0"] > tbl_bbox[3]), len(vis_lines))
            continue
        li += 1

    # --- Path B: Compact Unheaded 2D Grids (e.g., §4.1 3x3 & §4.6 4x4 derivative grids) ---
    rem_lines = [
        vl for vl in vis_lines
        if not any(_in_consumed_local(s) or _in_cmex_zone(s) for s in vl["spans"])
    ]
    _math_font_re = re.compile(r"CM(?:MI|SY|EX|BSY)|MS[AB]M|EUSM|Math", re.I)

    def _row_x_clusters(row_sp: list[dict[str, Any]], gap: float = 12.0) -> list[tuple[float, float]]:
        segs = sorted((s["x0"] - 1.0, s["x1"] + 1.0) for s in row_sp)
        out: list[tuple[float, float]] = []
        for sx0, sx1 in segs:
            if not out or sx0 - out[-1][1] >= gap:
                out.append((sx0, sx1))
            else:
                out[-1] = (out[-1][0], max(out[-1][1], sx1))
        return out

    def _is_label_only_band(band_sp: list[dict[str, Any]]) -> bool:
        if not band_sp:
            return False
        for s in band_sp:
            if _math_font_re.search(str(s.get("font", ""))):
                return False
            st = s["text"].strip()
            if any(ch in st for ch in ("∂", "=", "/", "(", ")")):
                return False
            if not re.match(r"^[A-Za-z][A-Za-z0-9\-]*$", st):
                return False
        return True

    gi = 0
    while gi < len(rem_lines):
        # Skip single left-margin intro lines ending in ':' (e.g. "possible Jacobian shapes visually:")
        v0_clusters = _split_line_clusters(rem_lines[gi]["spans"], gap_thresh=10.0)
        if len(v0_clusters) == 1 and v0_clusters[0]["text"].endswith(":"):
            gi += 1
            continue
        run_lines: list[dict[str, Any]] = []
        gj = gi
        while gj < len(rem_lines):
            vl = rem_lines[gj]
            if run_lines and (vl["y0"] - run_lines[-1]["y1"]) > body_font_size * 2.5:
                break
            vl_clusters = _split_line_clusters(vl["spans"], gap_thresh=10.0)
            v_txt = " ".join(c["text"] for c in vl_clusters)
            prose_w = [w for w in re.findall(r"\b[A-Za-z]{3,}\b", v_txt) if w.lower() not in {"diag", "sum", "max", "min"}]
            if len(prose_w) >= 4:
                break
            x_span = max(s["x1"] for s in vl["spans"]) - min(s["x0"] for s in vl["spans"])
            if x_span > page_width * 0.55 and len(v_txt) > 55:
                break
            run_lines.append(vl)
            gj += 1
        if len(run_lines) >= 4:
            all_grid_sp = [s for vl in run_lines for s in vl["spans"]]
            # Reject equation-only align* or wrapped prose+math blocks (e.g. p6, p20):
            # require >= 2 non-math short alphabetic label spans, zero prose connectors, and < 50% '=' lines.
            _all_txt_l = " ".join(s["text"].strip().lower() for s in all_grid_sp)
            if re.search(r"(?:^|\s)(?:and|or|giving|where|with|from|that|which|since|because|thus|therefore)\s", _all_txt_l):
                gi += 1
                continue
            upright_labels = {
                s["text"].strip()
                for s in all_grid_sp
                if not _math_font_re.search(str(s.get("font", "")))
                and re.match(r"^[A-Za-z][A-Za-z0-9\-]{1,}$", s["text"].strip())
                and s["text"].strip().lower() not in {"for", "and", "let", "diag", "sum", "max", "min"}
            }
            eq_line_cnt = sum(
                1 for vl in run_lines
                for _vt in (" ".join(s["text"] for s in vl["spans"]),)
                if "=" in _vt or re.search(r"\([^)]*=[^)]*\)", _vt)
            )
            if len(upright_labels) < 2 or eq_line_cnt >= len(run_lines) * 0.5:
                gi += 1
                continue

            # Build raw Y-bands by overlapping Y intervals (padded ±1.5pt), storing exact [y0, y1]
            raw_bands: list[tuple[float, float, list[dict[str, Any]]]] = []
            for s in sorted(all_grid_sp, key=lambda item: (item["y0"], item["x0"])):
                if not raw_bands or (s["y0"] - 1.5) > (raw_bands[-1][1] + 1.5):
                    raw_bands.append((s["y0"], s["y1"], [s]))
                else:
                    py0, py1, psp = raw_bands[-1]
                    psp.append(s)
                    raw_bands[-1] = (min(py0, s["y0"]), max(py1, s["y1"]), psp)

            # Attach label-only bands ('vector', 'scalar') to the row directly beneath
            row_bands: list[tuple[float, float, list[dict[str, Any]]]] = []
            idx_b = 0
            while idx_b < len(raw_bands):
                by0, by1, bsp = raw_bands[idx_b]
                if idx_b + 1 < len(raw_bands) and _is_label_only_band(bsp):
                    ny0, ny1, nsp = raw_bands[idx_b + 1]
                    if (ny0 - by1) <= 20.0 and any(
                        min(s1["x1"], s2["x1"]) + 12.0 >= max(s1["x0"], s2["x0"])
                        for s1 in bsp for s2 in nsp
                    ):
                        merged_sp = bsp + nsp
                        row_bands.append((min(by0, ny0), max(by1, ny1), merged_sp))
                        idx_b += 2
                        continue
                row_bands.append((by0, by1, bsp))
                idx_b += 1

            # Project col_bands from rows with >= 3 horizontal clusters (avoids spanning super-headers)
            row_cluster_counts = [len(_row_x_clusters(rb[2], gap=12.0)) for rb in row_bands]
            max_cl = max(row_cluster_counts) if row_cluster_counts else 0
            if max_cl >= 3:
                proj_spans = [
                    s for rb, cnt in zip(row_bands, row_cluster_counts) if cnt >= 3 for s in rb[2]
                ]
            else:
                proj_spans = all_grid_sp
            col_bands = _row_x_clusters(proj_spans, gap=12.0)

            if len(row_bands) >= 3 and 2 <= len(col_bands) <= 5:
                g_buckets: list[list[list[dict[str, Any]]]] = [
                    [[] for _ in col_bands] for _ in row_bands
                ]
                for ri, (_, _, rb_sp) in enumerate(row_bands):
                    for s in rb_sp:
                        ncx = (s["x0"] + s["x1"]) / 2.0
                        ci = min(
                            range(len(col_bands)),
                            key=lambda c_i: (
                                0.0
                                if col_bands[c_i][0] <= ncx <= col_bands[c_i][1]
                                else abs(ncx - (col_bands[c_i][0] + col_bands[c_i][1]) / 2.0)
                            ),
                        )
                        g_buckets[ri][ci].append(s)

                nonempty_rows = [sum(1 for c in rb if c) for rb in g_buckets]
                if sum(1 for k in nonempty_rows if k >= 2) >= 2:
                    rows_g: list[list[str]] = []
                    mcell_g: dict[str, dict[str, str]] = {}
                    for r_i, rb in enumerate(g_buckets):
                        r_strs: list[str] = []
                        for c_i, csp in enumerate(rb):
                            if not csp:
                                r_strs.append("")
                                continue
                            csp_s = sorted(csp, key=lambda s: (round(s["oy"] / 4.0), s["x0"]))
                            c_txt = re.sub(r"\s+", " ", " ".join(s["text"].strip() for s in csp_s)).strip()
                            c_rect = [
                                min(s["x0"] for s in csp) - 1.5,
                                min(s["y0"] for s in csp) - 1.5,
                                max(s["x1"] for s in csp) + 1.5,
                                max(s["y1"] for s in csp) + 1.5,
                            ]
                            if _table_cell_needs_native_math(page, c_rect, c_txt, is_header=(r_i == 0)):
                                c_bars = [
                                    hb for hb in hbars
                                    if hb.get("rect")
                                    and float(hb["rect"].x1) >= c_rect[0] - 2.0
                                    and float(hb["rect"].x0) <= c_rect[2] + 2.0
                                    and c_rect[1] - 2.0 <= float(hb["rect"].y0) <= c_rect[3] + 2.0
                                ]
                                ct, cf = reconstruct_spans_to_typst_math(
                                    [
                                        {
                                            "text": s["text"],
                                            "font": s["font"],
                                            "size": s["size"],
                                            "bbox": [s["x0"], s["y0"], s["x1"], s["y1"]],
                                            "origin": (s["x0"], s["oy"]),
                                        }
                                        for s in csp
                                    ],
                                    hbars=c_bars,
                                    body_font_size=body_font_size,
                                    is_display=False,
                                    page=page,
                                    region_bbox=c_rect,
                                    block_id=f"tblg_{r_i}_{c_i}",
                                )
                                if ct:
                                    mcell_g[f"{r_i},{c_i}"] = {"typst": ct, "fallback_text": cf or c_txt}
                                    if cf:
                                        c_txt = cf
                            r_strs.append(c_txt)
                        rows_g.append(r_strs)
                    md_g = _format_table_markdown(rows_g)
                    if md_g and mcell_g:
                        tbb = [
                            round(min(s["x0"] for s in all_grid_sp), 2),
                            round(min(s["y0"] for s in all_grid_sp), 2),
                            round(max(s["x1"] for s in all_grid_sp), 2),
                            round(max(s["y1"] for s in all_grid_sp), 2),
                        ]
                        if not any(_bbox_overlap_ratio(tbb, eb) >= 0.40 for eb in consumed_spans_boxes):
                            tables_out.append(
                                {
                                    "kind": "table",
                                    "bbox": tbb,
                                    "source_text": md_g,
                                    "rows": rows_g,
                                    "row_count": len(rows_g),
                                    "col_count": len(col_bands),
                                    "has_header_row": True,
                                    "math_cell_assets": {},
                                    "math_cell_typst": mcell_g,
                                }
                            )
                            consumed_spans_boxes.append(tbb)
                            gi = gj
                            continue
        gi += 1

    return tables_out


def _line_stats(ln: dict[str, Any], default_sz: float) -> tuple[str, float, float, float, float]:
    """Return `(raw_text, avg_sz, bold_ratio, italic_ratio, mono_ratio)` for one PyMuPDF line."""
    parts: list[str] = []
    tot = 0
    b_ch = 0
    i_ch = 0
    m_ch = 0
    w_sz = 0.0
    for sp in ln.get("spans", []):
        st = str(sp.get("text", ""))
        fn = str(sp.get("font", ""))
        is_mono_sp = bool(_MONOSPACE_FONT_RE.search(fn))
        if not is_mono_sp and _PUA_ICON_RE.search(st):
            st = _PUA_ICON_RE.sub("", st)
        parts.append(st)
        n = len(st.strip())
        if n <= 0:
            continue
        tot += n
        sz = float(sp.get("size", default_sz) or default_sz)
        w_sz += sz * n
        flags = int(sp.get("flags", 0))
        if (flags & 16) or ("bold" in fn.lower()) or ("black" in fn.lower()):
            b_ch += n
        if (flags & 2) or ("italic" in fn.lower()) or ("oblique" in fn.lower()):
            i_ch += n
        if is_mono_sp:
            m_ch += n
    raw = "".join(parts).rstrip()
    if tot == 0:
        return raw, default_sz, 0.0, 0.0, 0.0
    return raw, (w_sz / tot), (b_ch / tot), (i_ch / tot), (m_ch / tot)


def _attach_icons_to_text_items(
    icons: list[ExtractedIcon],
    text_items: list[dict[str, Any]],
) -> None:
    """Attach extracted 12–24pt inline UI icons to aligned card lines or text items."""
    for icon in icons:
        ic = icon.bbox
        icy = (ic[1] + ic[3]) / 2.0
        pt_sz = round(max(icon.pt_width, icon.pt_height), 1)

        # 1. Check card items whose bounding box encloses this icon and align to exact body line
        attached_to_card = False
        for item in text_items:
            if not item.get("is_card"):
                continue
            cb = item.get("bbox") or [0.0, 0.0, 0.0, 0.0]
            if not (cb[0] - 4.0 <= ic[0] and ic[2] <= cb[2] + 4.0 and cb[1] - 4.0 <= ic[1] and ic[3] <= cb[3] + 4.0):
                continue
            line_bboxes = item.get("card_body_line_bboxes") or []
            best_idx: int | None = None
            best_dy = 9999.0
            for l_idx, lb in enumerate(line_bboxes):
                if ic[2] > lb[0] + 6.0 or (lb[0] - ic[2]) > 36.0:
                    continue
                lcy = (lb[1] + lb[3]) / 2.0
                dy = abs(icy - lcy)
                if dy <= 16.0 and dy < best_dy:
                    best_dy = dy
                    best_idx = l_idx
            if best_idx is not None:
                line_icons = item.setdefault("line_icons", [])
                line_icons.append(
                    {
                        "line_index": best_idx,
                        "asset_path": icon.asset_path,
                        "pt_size": pt_sz,
                    }
                )
                item.setdefault("leading_icon_assets", []).append(icon.asset_path)
                attached_to_card = True
                break
        if attached_to_card:
            continue

        # 2. Match standalone text items positioned immediately to the right of the icon
        best_item: dict[str, Any] | None = None
        best_score = float("inf")
        for item in text_items:
            if item.get("kind") != "text" or item.get("is_card") or item.get("is_margin"):
                continue
            tb = item.get("bbox") or [0.0, 0.0, 0.0, 0.0]
            if ic[2] > tb[0] + 6.0 or (tb[0] - ic[2]) > 36.0:
                continue
            if not (tb[1] - 8.0 <= icy <= tb[3] + 8.0):
                continue
            tcy = (tb[1] + tb[3]) / 2.0
            score = abs(icy - tcy) + max(0.0, tb[0] - ic[2]) * 0.25
            if score < best_score:
                best_score = score
                best_item = item

        if best_item is not None:
            if not best_item.get("leading_icon_asset"):
                best_item["leading_icon_asset"] = icon.asset_path
                best_item["leading_icon_pt"] = pt_sz
            best_item.setdefault("leading_icon_assets", []).append(icon.asset_path)


def _extract_visual_containers_and_dots(
    page_drawings: list[dict[str, Any]],
    pdict: dict[str, Any],
    *,
    page_width: float,
    page_height: float,
    body_font_size: float,
    table_bboxes: list[list[float]],
    vector_crop_bboxes: list[list[float]],
    code_box_rects: list[list[float]],
) -> tuple[list[dict[str, Any]], list[list[float]], list[list[float]], list[list[float]]]:
    """Build unified items for code boxes, stat card grids, and callout boxes; return dot and checkbox rects."""
    consumed_bboxes: list[list[float]] = []
    container_items: list[dict[str, Any]] = []
    dot_rects: list[list[float]] = []
    checkbox_rects: list[list[float]] = []

    skip_zones = list(table_bboxes) + list(vector_crop_bboxes)

    # Collect bullet-dot micro rectangles & empty checkbox squares for downstream list labeling
    for d in page_drawings:
        r = d.get("rect")
        if r is None:
            continue
        rw = float(r.x1) - float(r.x0)
        rh = float(r.y1) - float(r.y0)
        fill = d.get("fill")
        if fill is not None and 1.8 <= rw <= _DARK_BULLET_DOT_MAX and 1.8 <= rh <= _DARK_BULLET_DOT_MAX:
            if sum(float(v) for v in fill[:3]) < 1.5:
                db = [float(r.x0), float(r.y0), float(r.x1), float(r.y1)]
                if not any(_bbox_overlap_ratio(db, sz) >= 0.30 for sz in skip_zones):
                    dot_rects.append(db)
        elif 6.0 <= rw <= 16.0 and 6.0 <= rh <= 16.0 and abs(rw - rh) <= 3.0:
            is_unfilled_or_light = fill is None or sum(float(v) for v in fill[:3]) >= 2.2
            has_stroke = d.get("color") is not None or d.get("type") in ("s", "fs")
            if is_unfilled_or_light and has_stroke:
                cb = [float(r.x0), float(r.y0), float(r.x1), float(r.y1)]
                if not any(_bbox_overlap_ratio(cb, sz) >= 0.30 for sz in skip_zones) and not _spans_in_rect(pdict, cb):
                    checkbox_rects.append(cb)

    # 1. Code container boxes (merge all lines cleanly with preserved indentation & blank lines)
    for cbox in code_box_rects:
        lines = _spans_in_rect(pdict, cbox)
        if not lines:
            continue
        lines.sort(key=lambda ln: (round(float(ln["bbox"][1]) / 3.0), float(ln["bbox"][0])))
        min_x0 = min(float(ln["bbox"][0]) for ln in lines)
        avg_sz_vals: list[float] = []
        rendered_lines: list[str] = []
        y_tops = [float(ln["bbox"][1]) for ln in lines]
        y_diffs = [y_tops[k] - y_tops[k - 1] for k in range(1, len(y_tops)) if y_tops[k] - y_tops[k - 1] > 4.0]
        med_step = sorted(y_diffs)[len(y_diffs) // 2] if y_diffs else 13.0
        prev_y0: float | None = None

        for ln in lines:
            raw_ln, l_sz, _, _, _ = _line_stats(ln, body_font_size)
            if not raw_ln.strip():
                continue
            avg_sz_vals.append(l_sz)
            cur_y0 = float(ln["bbox"][1])
            if prev_y0 is not None and (cur_y0 - prev_y0) > med_step * 1.55:
                rendered_lines.append("")
            lead_spaces = len(raw_ln) - len(raw_ln.lstrip(" "))
            if lead_spaces == 0 and float(ln["bbox"][0]) > min_x0 + 4.0:
                char_w = max(4.5, l_sz * 0.60)
                indent_n = max(1, round((float(ln["bbox"][0]) - min_x0) / char_w))
                raw_ln = (" " * indent_n) + raw_ln.lstrip(" ")
            rendered_lines.append(raw_ln)
            prev_y0 = cur_y0

        code_txt = "\n".join(rendered_lines).strip("\n")
        if not code_txt:
            continue
        avg_sz = sum(avg_sz_vals) / max(1, len(avg_sz_vals))
        container_items.append(
            {
                "kind": "text",
                "bbox": list(cbox),
                "text": code_txt,
                "raw_block": {"bbox": list(cbox), "lines": lines},
                "avg_font_size": round(avg_sz, 2),
                "is_bold": False,
                "is_italic": False,
                "is_mono": True,
                "is_code_box": True,
                "is_top_margin": False,
                "is_bottom_margin": False,
                "is_margin": False,
            }
        )
        consumed_bboxes.append(list(cbox))

    # 2. Stat Card boxes (stroke or light fill, medium width <= 56% page_width)
    is_slide_page = page_width > page_height * 1.15
    max_card_h = max(240.0, page_height * 0.82) if is_slide_page else 240.0
    card_rects: list[list[float]] = []
    for d in page_drawings:
        r = d.get("rect")
        if r is None:
            continue
        rw = float(r.x1) - float(r.x0)
        rh = float(r.y1) - float(r.y0)
        if not (135.0 <= rw <= page_width * 0.56 and 42.0 <= rh <= max_card_h):
            continue
        fill = d.get("fill")
        color = d.get("color")
        if color is None and (fill is None or sum(float(v) for v in fill[:3]) < 2.0):
            continue
        cand = [float(r.x0), float(r.y0), float(r.x1), float(r.y1)]
        if any(_bbox_overlap_ratio(cand, zb) >= 0.30 for zb in skip_zones + consumed_bboxes):
            continue
        if any(_bbox_overlap_ratio(cand, pr) >= 0.60 for pr in card_rects):
            continue
        if _spans_in_rect(pdict, cand):
            card_rects.append(cand)

    card_items: list[dict[str, Any]] = []
    for cbox in card_rects:
        lines = _spans_in_rect(pdict, cbox)
        has_row_peer = is_slide_page and any(
            pr is not cbox
            and abs(pr[1] - cbox[1]) <= 18.0
            and abs((pr[3] - pr[1]) - (cbox[3] - cbox[1])) <= 24.0
            for pr in card_rects
        )
        min_lines = 1 if has_row_peer else 2
        if len(lines) < min_lines:
            continue
        lines.sort(
            key=lambda ln: (
                round(((float(ln["bbox"][1]) + float(ln["bbox"][3])) / 2.0) / 6.0),
                float(ln["bbox"][0]),
            )
        )
        l_entries: list[tuple[str, float, list[float]]] = []
        for ln in lines:
            rt, lsz, _, _, _ = _line_stats(ln, body_font_size)
            cleaned_rt = _PUA_ICON_RE.sub("", rt).strip()
            if cleaned_rt:
                l_entries.append((cleaned_rt, lsz, [float(v) for v in ln["bbox"]]))
        if len(l_entries) < min_lines:
            continue

        # Merge same-row horizontal label items (e.g., S1 | S2 | S3 | S4, • | bullet text) into one line
        row_entries: list[tuple[str, float, list[float]]] = []
        for rt, lsz, lb in l_entries:
            prev_cy = ((row_entries[-1][2][1] + row_entries[-1][2][3]) / 2.0) if row_entries else 0.0
            cur_cy = (lb[1] + lb[3]) / 2.0
            if row_entries and abs(cur_cy - prev_cy) <= 4.5:
                prev_t, prev_sz, prev_b = row_entries[-1]
                gap_x = lb[0] - prev_b[2]
                sep = " · " if (gap_x >= 18.0 and prev_t not in {"•", "·", "-", "—", "*"}) else " "
                row_entries[-1] = (
                    f"{prev_t}{sep}{rt}",
                    max(prev_sz, lsz),
                    [min(prev_b[0], lb[0]), min(prev_b[1], lb[1]), max(prev_b[2], lb[2]), max(prev_b[3], lb[3])],
                )
            else:
                row_entries.append((rt, lsz, lb))

        body_line_bboxes: list[list[float]] = []
        if len(row_entries) == 1:
            title_line = row_entries[0][0]
            body_text = ""
        elif (
            len(row_entries) >= 3
            and re.fullmatch(r"\d{1,2}", row_entries[0][0])
            and len(row_entries[1][0]) <= 48
        ):
            title_line = f"{row_entries[0][0]} — {row_entries[1][0]}"
            body_start = 2
        else:
            title_line = row_entries[0][0]
            body_start = 1

        if len(row_entries) > 1:
            card_w = max(80.0, float(cbox[2]) - float(cbox[0]))
            body_chunks: list[str] = []
            prev_lb: list[float] | None = None
            prev_sz = row_entries[0][1]
            for rt, lsz, lb in row_entries[body_start:]:
                is_bullet_or_num = bool(_LIST_ITEM_RE.match(rt)) or bool(re.match(r"^\d{1,2}\b", rt))
                if not body_chunks:
                    body_chunks.append(rt)
                    body_line_bboxes.append(list(lb))
                else:
                    v_gap = (lb[1] - prev_lb[3]) if prev_lb else 0.0
                    prev_short_sent = bool(re.search(r"[.!?]$", body_chunks[-1])) and prev_lb is not None and (prev_lb[2] - float(cbox[0])) < card_w * 0.85
                    if is_bullet_or_num or v_gap > max(prev_sz * 0.65, 10.0) or prev_short_sent:
                        body_chunks.append(rt)
                        body_line_bboxes.append(list(lb))
                    else:
                        body_chunks[-1] = _join_hyphenated_wrap(body_chunks[-1], rt)
                        cur_b = body_line_bboxes[-1]
                        body_line_bboxes[-1] = [
                            min(cur_b[0], lb[0]),
                            min(cur_b[1], lb[1]),
                            max(cur_b[2], lb[2]),
                            max(cur_b[3], lb[3]),
                        ]
                prev_lb = lb
                prev_sz = lsz
            body_text = "\n".join(re.sub(r"[ \t]{2,}", " ", c).strip() for c in body_chunks if c.strip())

        card_text = f"{title_line}\n{body_text}" if body_text else title_line
        card_item = {
            "kind": "text",
            "bbox": list(cbox),
            "text": card_text,
            "raw_block": {"bbox": list(cbox), "lines": lines},
            "avg_font_size": round(row_entries[1][1] if len(row_entries) > 1 else row_entries[0][1], 2),
            "is_bold": False,
            "is_italic": False,
            "is_mono": False,
            "is_card": True,
            "card_title": title_line,
            "card_body": body_text,
            "card_body_line_bboxes": body_line_bboxes,
            "is_top_margin": False,
            "is_bottom_margin": False,
            "is_margin": False,
        }
        card_items.append(card_item)
        consumed_bboxes.append(list(cbox))

    for ci in card_items:
        row_peers = 1 + sum(
            1
            for peer in card_items
            if peer is not ci and abs(peer["bbox"][1] - ci["bbox"][1]) <= 14.0
        )
        ch = float(ci["bbox"][3]) - float(ci["bbox"][1])
        ci["card_grid_cols"] = min(3, row_peers) if (2 <= row_peers <= 3 and ch <= 265.0) else (2 if row_peers >= 2 and ch <= 240.0 else 1)
        container_items.append(ci)

    # 3. Callout boxes (wide light-tinted rectangles)
    for d in page_drawings:
        r = d.get("rect")
        fill = d.get("fill")
        if r is None or fill is None:
            continue
        rw = float(r.x1) - float(r.x0)
        rh = float(r.y1) - float(r.y0)
        fill_sum = sum(float(v) for v in fill[:3])
        if not (rw >= page_width * 0.55 and 28.0 <= rh <= page_height * 0.45):
            continue
        if not (2.30 <= fill_sum <= 2.96):
            continue
        cand = [float(r.x0), float(r.y0), float(r.x1), float(r.y1)]
        if any(_bbox_overlap_ratio(cand, zb) >= 0.30 for zb in skip_zones + consumed_bboxes):
            continue
        lines = _spans_in_rect(pdict, cand)
        if not lines:
            continue
        lines.sort(key=lambda ln: (round(float(ln["bbox"][1]) / 3.0), float(ln["bbox"][0])))
        l_texts: list[str] = []
        l_sizes: list[float] = []
        mono_cnt = 0
        for ln in lines:
            rt, lsz, _, _, m_r = _line_stats(ln, body_font_size)
            if rt.strip():
                l_texts.append(rt.strip())
                l_sizes.append(lsz)
                if m_r >= 0.70:
                    mono_cnt += 1
        if not l_texts or mono_cnt == len(l_texts):
            continue
        c_text = _clean_joined_lines(l_texts, preserve_newlines=False)
        container_items.append(
            {
                "kind": "text",
                "bbox": list(cand),
                "text": c_text,
                "raw_block": {"bbox": list(cand), "lines": lines},
                "avg_font_size": round(sum(l_sizes) / len(l_sizes), 2),
                "is_bold": False,
                "is_italic": False,
                "is_mono": False,
                "is_callout": True,
                "is_top_margin": False,
                "is_bottom_margin": False,
                "is_margin": False,
            }
        )
        consumed_bboxes.append(list(cand))

    return container_items, consumed_bboxes, dot_rects, checkbox_rects


def _merge_split_prose_lines(
    raw_text_items: list[dict[str, Any]],
    *,
    page_width: float,
    body_font_size: float,
    is_two_col: bool,
    gutter_x: float,
) -> list[dict[str, Any]]:
    """Reassemble consecutive single-line prose blocks and list continuations emitted separately by PyMuPDF."""
    if len(raw_text_items) <= 1:
        return raw_text_items

    printable_w = max(page_width * 0.50, max(float(it["bbox"][2]) for it in raw_text_items) - min(float(it["bbox"][0]) for it in raw_text_items))

    def _bucket(it: dict[str, Any]) -> str:
        if not is_two_col:
            return "full"
        return _classify_column_bucket(it["bbox"], gutter_x, printable_w)

    ordered = sorted(
        raw_text_items,
        key=lambda it: (round(float(it["bbox"][1]) / 4.0), float(it["bbox"][0])),
    )
    bucket_right: dict[str, float] = {}
    for it in ordered:
        if it.get("is_margin") or it.get("is_card") or it.get("is_mono"):
            continue
        bk = _bucket(it)
        bucket_right[bk] = max(bucket_right.get(bk, 0.0), float(it["bbox"][2]))

    out: list[dict[str, Any]] = []
    # Track last mutable item per column bucket so 2-column pages merge within their own column
    last_by_bucket: dict[str, dict[str, Any]] = {}

    for item in ordered:
        bk = _bucket(item)
        if (
            item.get("is_margin")
            or item.get("is_card")
            or item.get("is_callout")
            or _CAPTION_RE.match(item.get("text", ""))
        ):
            last_by_bucket.pop(bk, None)
            out.append(item)
            continue

        prev = last_by_bucket.get(bk)
        if prev is None:
            last_by_bucket[bk] = item
            out.append(item)
            continue

        # Merge adjacent standalone monospace lines if outside a code container
        if prev.get("is_mono") and item.get("is_mono") and not prev.get("is_code_box") and not item.get("is_code_box"):
            gap_y = float(item["bbox"][1]) - float(prev["bbox"][3])
            if -2.0 <= gap_y <= 18.0 and abs(float(item["bbox"][0]) - float(prev["bbox"][0])) <= 45.0:
                prev["text"] = prev["text"] + "\n" + item["text"]
                prev["bbox"] = [
                    min(prev["bbox"][0], item["bbox"][0]),
                    min(prev["bbox"][1], item["bbox"][1]),
                    max(prev["bbox"][2], item["bbox"][2]),
                    max(prev["bbox"][3], item["bbox"][3]),
                ]
                prev_lines = list((prev.get("raw_block") or {}).get("lines") or [])
                cur_lines = list((item.get("raw_block") or {}).get("lines") or [])
                prev["raw_block"] = dict(prev.get("raw_block") or {}, lines=prev_lines + cur_lines, bbox=prev["bbox"])
                continue

        if prev.get("is_mono") or item.get("is_mono"):
            last_by_bucket[bk] = item
            out.append(item)
            continue

        p_sz = float(prev.get("avg_font_size", body_font_size) or body_font_size)
        c_sz = float(item.get("avg_font_size", body_font_size) or body_font_size)
        p_txt = (prev.get("text") or "").strip()
        c_txt = (item.get("text") or "").strip()
        p_ends_sent = bool(re.search(r'[.!?:"”)]$', p_txt))

        # Never merge genuine headings or mismatched font sizes (allow wrapped 12pt lead paragraphs)
        if (
            p_sz >= body_font_size * 1.32
            or c_sz >= body_font_size * 1.32
            or abs(p_sz - c_sz) > 1.2
            or (p_sz >= body_font_size * 1.16 and not p_ends_sent and len(p_txt) <= 45 and len(c_txt) <= 45)
            or _METRIC_ONLY_RE.match(p_txt)
            or _METRIC_ONLY_RE.match(c_txt)
        ):
            last_by_bucket[bk] = item
            out.append(item)
            continue

        gap_y = float(item["bbox"][1]) - float(prev["bbox"][3])
        same_line = (
            abs(float(item["bbox"][1]) - float(prev["bbox"][1])) <= 4.0
            and float(prev["bbox"][2]) - 2.0 <= float(item["bbox"][0]) <= float(prev["bbox"][2]) + 22.0
        )
        vert_cont = (
            -2.0 <= gap_y <= max(p_sz * 0.95, 11.5)
            and (
                abs(float(item["bbox"][0]) - float(prev["bbox"][0])) <= 22.0
                or (
                    bool(_LIST_ITEM_RE.match(p_txt))
                    and float(prev["bbox"][0]) - 4.0 <= float(item["bbox"][0]) <= float(prev["bbox"][0]) + 30.0
                )
            )
        )

        col_r = bucket_right.get(bk, float(prev["bbox"][2]))
        col_w = max(120.0, col_r - float(prev["bbox"][0]))
        prev_raw_lines = (prev.get("raw_block") or {}).get("lines") or []
        prev_last_x1 = (
            float(prev_raw_lines[-1]["bbox"][2])
            if prev_raw_lines and prev_raw_lines[-1].get("bbox")
            else float(prev["bbox"][2])
        )
        short_bold_subhead = (
            bool(prev.get("is_bold"))
            and not bool(item.get("is_bold"))
            and (col_r - prev_last_x1) > col_w * 0.25
        )
        short_para_end = (
            p_ends_sent
            and not bool(_LIST_ITEM_RE.match(p_txt))
            and (col_r - prev_last_x1) > col_w * 0.25
        )

        if (
            (same_line or vert_cont)
            and not _LIST_ITEM_RE.match(c_txt)
            and not short_bold_subhead
            and not short_para_end
        ):
            joined = _join_hyphenated_wrap(p_txt, c_txt)
            prev["text"] = re.sub(r"[ \t]{2,}", " ", joined).strip()
            prev["bbox"] = [
                min(prev["bbox"][0], item["bbox"][0]),
                min(prev["bbox"][1], item["bbox"][1]),
                max(prev["bbox"][2], item["bbox"][2]),
                max(prev["bbox"][3], item["bbox"][3]),
            ]
            prev_lines = list((prev.get("raw_block") or {}).get("lines") or [])
            cur_lines = list((item.get("raw_block") or {}).get("lines") or [])
            prev["raw_block"] = dict(prev.get("raw_block") or {}, lines=prev_lines + cur_lines, bbox=prev["bbox"])
            if len(p_txt) < len(c_txt):
                prev["is_bold"] = bool(prev.get("is_bold") and item.get("is_bold"))
            continue

        last_by_bucket[bk] = item
        out.append(item)

    return out


def _detect_two_column_layout(
    items: list[dict[str, Any]],
    page_width: float,
    page_height: float | None = None,
) -> tuple[bool, float, float]:
    """Detect genuine two-column layout and locate the cleanest vertical gutter.

    Returns:
        `(is_two_col, gutter_x, printable_width)`.
    """
    is_slide_page = bool(page_height and page_width > page_height * 1.15)
    body_items = [
        it for it in items
        if not it.get("is_margin") and (is_slide_page or not it.get("is_card"))
    ]
    if len(body_items) < 4:
        return False, page_width / 2.0, page_width

    if is_slide_page:
        # Multi-column slide card grids (3+ columns in a row) are handled by _sort_slide_band_columns,
        # not forced into an asymmetric 2-column split.
        card_items_only = [it for it in body_items if it.get("is_card")]
        for ci in card_items_only:
            row_peers = sum(
                1 for peer in card_items_only
                if abs(float(peer["bbox"][1]) - float(ci["bbox"][1])) <= 18.0
            )
            if row_peers >= 3:
                return False, page_width / 2.0, page_width

    content_x0 = min(float(it["bbox"][0]) for it in body_items)
    content_x1 = max(float(it["bbox"][2]) for it in body_items)
    printable_w = max(page_width * 0.50, content_x1 - content_x0)
    center_x = (content_x0 + content_x1) / 2.0

    narrow_ratio = 0.74 if is_slide_page else 0.56
    narrow_items = [
        it for it in body_items
        if (float(it["bbox"][2]) - float(it["bbox"][0])) < printable_w * narrow_ratio
    ]
    if len(narrow_items) < 4:
        return False, center_x, printable_w

    # Scan candidate vertical gutter lines (wider range for asymmetric slide columns)
    scan_lo = content_x0 + printable_w * (0.22 if is_slide_page else 0.35)
    scan_hi = content_x0 + printable_w * (0.78 if is_slide_page else 0.65)
    best_gutter = center_x
    best_score: tuple[int, float, float] | None = None

    x = scan_lo
    while x <= scan_hi + 0.5:
        left_side = [it for it in narrow_items if float(it["bbox"][2]) <= x + 6.0]
        right_side = [it for it in narrow_items if float(it["bbox"][0]) >= x - 6.0]
        crossing = [
            it for it in narrow_items
            if float(it["bbox"][0]) < x - 6.0 and float(it["bbox"][2]) > x + 6.0
        ]
        if len(left_side) >= 2 and len(right_side) >= 2:
            max_lx1 = max(float(it["bbox"][2]) for it in left_side)
            min_rx0 = min(float(it["bbox"][0]) for it in right_side)
            gap = min_rx0 - max_lx1
            # Minimize crossing narrow blocks, maximize gutter gap, prefer closest to center
            score = (len(crossing), -gap, abs(x - center_x))
            if best_score is None or score < best_score:
                best_score = score
                best_gutter = (max_lx1 + min_rx0) / 2.0 if gap >= 0.0 else x
        x += 2.0

    if best_score is None:
        return False, center_x, printable_w

    left_narrow = [it for it in narrow_items if float(it["bbox"][2]) <= best_gutter + 12.0]
    right_narrow = [it for it in narrow_items if float(it["bbox"][0]) >= best_gutter - 12.0]
    crossing_narrow = [
        it for it in narrow_items
        if float(it["bbox"][0]) < best_gutter - 12.0 and float(it["bbox"][2]) > best_gutter + 12.0
    ]

    if len(left_narrow) < 2 or len(right_narrow) < 2:
        return False, center_x, printable_w
    if (len(crossing_narrow) / max(1, len(narrow_items))) > 0.20:
        return False, center_x, printable_w

    l_min_y = min(float(it["bbox"][1]) for it in left_narrow)
    l_max_y = max(float(it["bbox"][3]) for it in left_narrow)
    r_min_y = min(float(it["bbox"][1]) for it in right_narrow)
    r_max_y = max(float(it["bbox"][3]) for it in right_narrow)
    overlap_y = min(l_max_y, r_max_y) - max(l_min_y, r_min_y)
    if overlap_y < 45.0:
        return False, center_x, printable_w

    return True, best_gutter, printable_w


def _classify_column_bucket(
    bbox: list[float],
    gutter_x: float,
    printable_w: float,
    *,
    is_slide_page: bool = False,
) -> str:
    """Classify a bounding box on a two-column page as 'full', 'left', or 'right'."""
    x0, _, x1, _ = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    w = x1 - x0
    spans_gutter = x0 < gutter_x - 12.0 and x1 > gutter_x + 12.0
    full_ratio = 0.78 if is_slide_page else 0.60
    if w >= printable_w * full_ratio or spans_gutter:
        return "full"
    return "left" if ((x0 + x1) / 2.0) < gutter_x else "right"


def _link_images_to_captions_column_aware(
    images: list[ExtractedImage],
    caption_candidates: list[dict[str, Any]],
    *,
    is_two_col: bool,
    gutter_x: float,
    printable_w: float,
) -> dict[int, int]:
    """Link images to captions while respecting column boundaries on two-column pages."""
    if not images or not caption_candidates:
        return {}
    if not is_two_col:
        return link_images_to_captions(images, caption_candidates)

    img_buckets: dict[str, list[int]] = {"left": [], "right": [], "full": []}
    cap_buckets: dict[str, list[int]] = {"left": [], "right": [], "full": []}
    for idx, img in enumerate(images):
        img_buckets[_classify_column_bucket(img.bbox, gutter_x, printable_w)].append(idx)
    for idx, cap in enumerate(caption_candidates):
        cb = cap.get("bbox")
        if cb and len(cb) == 4:
            cap_buckets[_classify_column_bucket(cb, gutter_x, printable_w)].append(idx)

    links: dict[int, int] = {}
    used_caps: set[int] = set()

    # 1. Link strictly within left, right, and full buckets first
    for bucket in ("left", "right", "full"):
        b_img_idxs = img_buckets[bucket]
        b_cap_idxs = cap_buckets[bucket]
        if not b_img_idxs or not b_cap_idxs:
            continue
        sub_imgs = [images[i] for i in b_img_idxs]
        sub_caps = [caption_candidates[c] for c in b_cap_idxs]
        sub_links = link_images_to_captions(sub_imgs, sub_caps)
        for local_i, local_c in sub_links.items():
            orig_i = b_img_idxs[local_i]
            orig_c = b_cap_idxs[local_c]
            links[orig_i] = orig_c
            used_caps.add(orig_c)

    # 2. Allow unlinked full-width figures to match remaining unclaimed captions directly below/above them
    unlinked_full_imgs = [i for i in img_buckets["full"] if i not in links]
    remaining_caps = [c for c in range(len(caption_candidates)) if c not in used_caps]
    if unlinked_full_imgs and remaining_caps:
        sub_imgs = [images[i] for i in unlinked_full_imgs]
        sub_caps = [caption_candidates[c] for c in remaining_caps]
        sub_links = link_images_to_captions(sub_imgs, sub_caps)
        for local_i, local_c in sub_links.items():
            orig_i = unlinked_full_imgs[local_i]
            orig_c = remaining_caps[local_c]
            links[orig_i] = orig_c
            used_caps.add(orig_c)

    return links


def _sort_slide_band_columns(band_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order multi-column slide rows and column strips cleanly without interleaving."""
    if len(band_items) <= 1:
        return list(band_items)

    # Split into vertical row sub-bands: cards stack as distinct rows (gap >= 16pt),
    # while non-card captions directly below a card (gap <= 32pt) stay with that row.
    y_sorted = sorted(band_items, key=lambda it: (float(it["bbox"][1]), float(it["bbox"][0])))
    row_bands: list[list[dict[str, Any]]] = []
    cur_band: list[dict[str, Any]] = []
    cur_max_y1 = -1e9
    cur_card_max_y1 = -1e9

    for it in y_sorted:
        y0 = float(it["bbox"][1])
        y1 = float(it["bbox"][3])
        if not cur_band:
            cur_band = [it]
            cur_max_y1 = y1
            if it.get("is_card"):
                cur_card_max_y1 = y1
            continue
        card_split = bool(it.get("is_card")) and cur_card_max_y1 > -1e8 and (y0 - cur_card_max_y1) >= 16.0
        gap_split = (y0 - cur_max_y1) >= 28.0
        if card_split or gap_split:
            row_bands.append(cur_band)
            cur_band = [it]
            cur_max_y1 = y1
            cur_card_max_y1 = y1 if it.get("is_card") else -1e9
        else:
            cur_band.append(it)
            cur_max_y1 = max(cur_max_y1, y1)
            if it.get("is_card"):
                cur_card_max_y1 = max(cur_card_max_y1, y1)
    if cur_band:
        row_bands.append(cur_band)

    out: list[dict[str, Any]] = []
    for rb in row_bands:
        if len(rb) <= 1:
            out.extend(rb)
            continue
        x_sorted = sorted(rb, key=lambda it: (float(it["bbox"][0]), float(it["bbox"][1])))
        col_clusters: list[tuple[float, list[dict[str, Any]]]] = []
        cur_items: list[dict[str, Any]] = []
        cur_x1 = -1e9
        for it in x_sorted:
            ix0, ix1 = float(it["bbox"][0]), float(it["bbox"][2])
            if not cur_items:
                cur_items = [it]
                cur_x1 = ix1
            elif ix0 - cur_x1 >= 18.0:
                col_clusters.append((float(cur_items[0]["bbox"][0]), cur_items))
                cur_items = [it]
                cur_x1 = ix1
            else:
                cur_items.append(it)
                cur_x1 = max(cur_x1, ix1)
        if cur_items:
            col_clusters.append((float(cur_items[0]["bbox"][0]), cur_items))

        if len(col_clusters) >= 2:
            col_clusters.sort(key=lambda pair: pair[0])
            for _, cl in col_clusters:
                cl.sort(key=lambda it: (round(float(it["bbox"][1]) / 4.0), float(it["bbox"][0])))
                out.extend(cl)
        else:
            rb.sort(key=lambda it: (round(float(it["bbox"][1]) / 5.0), float(it["bbox"][0])))
            out.extend(rb)
    return out


def _sort_items_reading_order(
    items: list[dict[str, Any]],
    page_width: float,
    page_height: float | None = None,
) -> list[dict[str, Any]]:
    """Sort page items (text, tables, images) in band-aware single- or two-column reading order."""
    if len(items) <= 1:
        return items

    is_slide_page = bool(page_height and page_width > page_height * 1.15)
    top_margins = [it for it in items if it.get("is_margin") and it.get("is_top_margin")]
    bottom_margins = [it for it in items if it.get("is_margin") and not it.get("is_top_margin")]
    body_items = [it for it in items if not it.get("is_margin")]

    top_margins.sort(key=lambda it: (round(it["bbox"][1] / 5.0), it["bbox"][0]))
    bottom_margins.sort(key=lambda it: (round(it["bbox"][1] / 5.0), it["bbox"][0]))

    is_two_col, gutter_x, printable_w = _detect_two_column_layout(
        body_items, page_width, page_height=page_height
    )
    if not is_two_col:
        if is_slide_page:
            return top_margins + _sort_slide_band_columns(body_items) + bottom_margins
        body_sorted = sorted(body_items, key=lambda it: (round(it["bbox"][1] / 5.0), it["bbox"][0]))
        return top_margins + body_sorted + bottom_margins

    # Partition body elements into horizontal bands separated by full-width spanning elements
    full_width: list[dict[str, Any]] = []
    column_items: list[dict[str, Any]] = []
    for it in body_items:
        if _classify_column_bucket(it["bbox"], gutter_x, printable_w, is_slide_page=is_slide_page) == "full":
            full_width.append(it)
        else:
            column_items.append(it)

    full_width.sort(key=lambda it: (it["bbox"][1], it["bbox"][0]))

    ordered: list[dict[str, Any]] = []
    remaining = list(column_items)

    def _flush_band(band_items: list[dict[str, Any]]) -> None:
        if not band_items:
            return
        left_col = [it for it in band_items if ((it["bbox"][0] + it["bbox"][2]) / 2.0) < gutter_x]
        right_col = [it for it in band_items if ((it["bbox"][0] + it["bbox"][2]) / 2.0) >= gutter_x]
        if is_slide_page:
            ordered.extend(_sort_slide_band_columns(left_col))
            ordered.extend(_sort_slide_band_columns(right_col))
        else:
            left_col.sort(key=lambda it: (round(it["bbox"][1] / 4.0), it["bbox"][0]))
            right_col.sort(key=lambda it: (round(it["bbox"][1] / 4.0), it["bbox"][0]))
            ordered.extend(left_col)
            ordered.extend(right_col)

    for fw in full_width:
        fw_y0 = float(fw["bbox"][1])
        above = [it for it in remaining if ((float(it["bbox"][1]) + float(it["bbox"][3])) / 2.0) < fw_y0]
        remaining = [it for it in remaining if ((float(it["bbox"][1]) + float(it["bbox"][3])) / 2.0) >= fw_y0]
        _flush_band(above)
        ordered.append(fw)

    _flush_band(remaining)
    return top_margins + ordered + bottom_margins


def _garbled_char_ratio(text: str) -> float:
    """Return fraction of non-whitespace characters that are garbled (U+FFFD, PUA, control chars)."""
    if not text:
        return 0.0
    nonspace = [ch for ch in text if not ch.isspace()]
    if not nonspace:
        return 0.0
    bad = 0
    for ch in nonspace:
        cp = ord(ch)
        if cp == 0xFFFD or (0xE000 <= cp <= 0xF8FF) or (cp < 32 and ch not in ("\n", "\r", "\t")):
            bad += 1
    return bad / len(nonspace)


class PDFParser(BaseParser):
    """Digital, scanned, and mixed PDF inspector and extractor built on PyMuPDF + OCR."""

    def inspect(self, source_path: str | Path) -> InspectionReport:
        src = Path(source_path).expanduser().resolve()
        if not src.exists() or not src.is_file():
            raise FileNotFoundError(f"Source PDF not found: {src}")

        source_sha256 = compute_file_sha256(src)
        file_size = src.stat().st_size

        doc = fitz.open(str(src))
        try:
            page_count = doc.page_count
            meta = doc.metadata or {}
            title = str(meta.get("title") or "").strip() or src.stem
            raw_toc = doc.get_toc(simple=False) or []
            toc_entries = [
                {"level": int(e[0]), "title": str(e[1]).strip(), "page": int(e[2])}
                for e in raw_toc
                if len(e) >= 3
            ]
            chapters, chapter_detection = _derive_chapters_from_toc(raw_toc, page_count)
            if not chapters:
                chapters, chapter_detection = _detect_chapters_heuristic(doc, page_count, title)

            page_stats: list[dict[str, Any]] = []
            ocr_pages: list[int] = []
            ocr_page_reasons: dict[str, str] = {}
            total_images = 0
            digital_pages = 0
            scanned_pages = 0
            mixed_pages = 0

            for idx in range(page_count):
                page = doc[idx]
                page_num = idx + 1
                text = page.get_text("text") or ""
                nonspace_chars = len(re.sub(r"\s+", "", text))
                words = len(text.split())
                garbled_ratio = _garbled_char_ratio(text)
                vis = inspect_pdf_page_visuals(page, nonspace_chars=nonspace_chars)

                page_area = max(1.0, float(page.rect.width * page.rect.height))
                try:
                    img_infos = page.get_image_info(xrefs=True)
                except Exception:
                    img_infos = []

                img_count = len(img_infos)
                total_images += img_count
                img_area = 0.0
                for info in img_infos:
                    b = info.get("bbox")
                    if b and len(b) == 4:
                        w = max(0.0, float(b[2]) - float(b[0]))
                        h = max(0.0, float(b[3]) - float(b[1]))
                        img_area += w * h
                img_area_ratio = min(1.0, img_area / page_area)

                ocr_reason: str | None = None
                if should_ocr_page(nonspace_chars, img_area_ratio, garbled_ratio):
                    if nonspace_chars == 0 or img_area_ratio >= 0.75:
                        p_class = "scanned"
                        ocr_needed = True
                        ocr_reason = "full_page_raster_image" if nonspace_chars == 0 else "no_text_layer"
                        scanned_pages += 1
                    else:
                        p_class = "mixed"
                        ocr_needed = True
                        ocr_reason = "sparse_or_garbled_text_layer"
                        mixed_pages += 1
                    ocr_pages.append(page_num)
                elif nonspace_chars < 30 and img_count == 0 and not has_usable_text_layer(nonspace_chars, garbled_ratio):
                    p_class = "blank"
                    ocr_needed = False
                else:
                    p_class = "digital"
                    ocr_needed = False
                    digital_pages += 1

                if ocr_needed and ocr_reason:
                    ocr_page_reasons[str(page_num)] = ocr_reason

                page_stats.append(
                    {
                        "page": page_num,
                        "char_count": nonspace_chars,
                        "word_count": words,
                        "image_count": img_count,
                        "image_area_ratio": round(img_area_ratio, 3),
                        "classification": p_class,
                        "ocr_needed": ocr_needed,
                        "ocr_reason": ocr_reason,
                        "width_pt": vis["width_pt"],
                        "height_pt": vis["height_pt"],
                        "aspect_ratio": vis["aspect_ratio"],
                        "aspect_ratio_label": vis["aspect_ratio_label"],
                        "orientation": vis["orientation"],
                        "is_landscape": vis["is_landscape"],
                        "substantive_rasters": vis["substantive_rasters"],
                        "small_icons": vis["small_icons"],
                        "has_vector_diagram_candidate": vis["has_vector_diagram_candidate"],
                        "vector_diagram_regions": vis["vector_diagram_regions"],
                        "hero_overlay_stack": vis["hero_overlay_stack"],
                    }
                )

            inv = inspect_pdf_visual_inventory(doc)
            slide_detection: dict[str, Any] = {
                "is_slide_deck": inv["is_slide_deck"],
                "landscape_pages": inv["landscape_pages"],
                "portrait_pages": inv["portrait_pages"],
                "landscape_ratio": inv["landscape_ratio"],
                "dominant_size_pt": inv["dominant_size_pt"],
                "dominant_aspect_ratio": inv["dominant_aspect_ratio"],
                "visual_inventory": {
                    "substantive_rasters": inv["substantive_rasters"],
                    "small_icons": inv["small_icons"],
                    "vector_diagram_candidate_pages": inv["vector_diagram_candidate_pages"],
                    "hero_overlay_pages": inv["hero_overlay_pages"],
                },
            }

            warnings: list[str] = []
            if scanned_pages > 0 and digital_pages == 0 and mixed_pages == 0:
                pdf_classification = "scanned"
                warnings.append(
                    f"PDF appears scanned ({scanned_pages}/{page_count} pages require OCR; extract with --ocr auto)."
                )
            elif scanned_pages > 0 or mixed_pages > 0:
                pdf_classification = "mixed"
                warnings.append(
                    f"PDF is mixed ({len(ocr_pages)} OCR-dependent pages: {ocr_pages[:15]}; extract with --ocr auto)."
                )
            else:
                pdf_classification = "digital"

            if doc.is_encrypted:
                warnings.append("Source PDF is encrypted/restricted.")
            for note in chapter_detection.get("ambiguity_notes", []):
                warnings.append(f"Chapter detection note: {note}")

            return InspectionReport(
                source_path=str(src),
                source_sha256=source_sha256,
                source_format="pdf",
                file_size_bytes=file_size,
                title=title,
                page_count=page_count,
                pdf_classification=pdf_classification,
                has_toc=bool(toc_entries),
                toc_entries=toc_entries,
                chapters=chapters,
                total_images=total_images,
                ocr_dependent_pages=ocr_pages,
                page_stats=page_stats,
                warnings=warnings,
                metadata={
                    "ocr_page_reasons": ocr_page_reasons,
                    "slide_detection": slide_detection,
                },
            )
        finally:
            doc.close()

    def _compute_body_font_size(self, doc: fitz.Document, selected_pages: list[int]) -> float:
        """Compute character-weighted median font size across selected pages."""
        size_weights: Counter[float] = Counter()
        for page_num in selected_pages:
            page = doc[page_num - 1]
            pdict = page.get_text("dict")
            for block in pdict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        txt = str(span.get("text", "")).strip()
                        if not txt:
                            continue
                        sz = round(float(span.get("size", 10.0)) * 2.0) / 2.0
                        if 5.0 <= sz <= 40.0:
                            size_weights[sz] += len(txt)

        if not size_weights:
            return 10.0

        total = sum(size_weights.values())
        cumulative = 0
        for sz, weight in sorted(size_weights.items()):
            cumulative += weight
            if cumulative >= total / 2.0:
                return sz
        return 10.0

    def _detect_repeating_headers_footers(
        self,
        doc: fitz.Document,
        selected_pages: list[int],
    ) -> tuple[set[str], set[str]]:
        """Identify recurring running header and footer signatures across pages."""
        if len(selected_pages) < 2:
            return set(), set()

        header_counts: Counter[str] = Counter()
        header_prefix_counts: Counter[str] = Counter()
        footer_counts: Counter[str] = Counter()

        for page_num in selected_pages:
            page = doc[page_num - 1]
            ph = float(page.rect.height)
            seen_h: set[str] = set()
            seen_hp: set[str] = set()
            seen_f: set[str] = set()
            for block in page.get_text("dict").get("blocks", []):
                if block.get("type") != 0:
                    continue
                b = block.get("bbox", [0, 0, 0, 0])
                lines_txt = [
                    "".join(str(sp.get("text", "")) for sp in ln.get("spans", []))
                    for ln in block.get("lines", [])
                ]
                text = _clean_joined_lines(lines_txt)
                if not text or len(text) > 140:
                    continue
                sig = _normalize_margin_signature(text)
                if b[3] <= ph * 0.10:
                    seen_h.add(sig)
                    words = sig.split()
                    if b[3] <= ph * 0.08 and len(words) >= 4:
                        seen_hp.add(" ".join(words[:4]))
                elif b[1] >= ph * 0.90:
                    seen_f.add(sig)
            for s in seen_h:
                header_counts[s] += 1
            for sp in seen_hp:
                header_prefix_counts[sp] += 1
            for s in seen_f:
                footer_counts[s] += 1

        threshold = max(2, int(len(selected_pages) * 0.40))
        headers = {sig for sig, cnt in header_counts.items() if cnt >= threshold}
        headers |= {f"PREFIX:{sp}" for sp, cnt in header_prefix_counts.items() if cnt >= threshold}
        footers = {sig for sig, cnt in footer_counts.items() if cnt >= threshold}
        return headers, footers

    def _extract_page_tables(
        self,
        page: fitz.Page,
        assets_dir: Path | None = None,
        page_num: int = 1,
        *,
        page_drawings: list[dict[str, Any]] | None = None,
        page_dict: dict[str, Any] | None = None,
        body_font_size: float = 10.5,
        prefiltered_hbars: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Extract data tables via find_tables(), horizontal-rule detection, and whitespace alignment."""
        extracted: list[dict[str, Any]] = []
        hbars = prefiltered_hbars if prefiltered_hbars is not None else filter_fraction_bar_drawings(page_drawings or [])
        if hasattr(page, "find_tables"):
            try:
                with redirect_stdout(io.StringIO()):
                    finder = page.find_tables()
                tables = list(finder.tables) if finder else []
            except Exception:
                tables = []

            for t_idx, tbl in enumerate(tables, start=1):
                try:
                    raw_rows = tbl.extract()
                except Exception:
                    continue
                if not raw_rows or len(raw_rows) < 2:
                    continue
                col_count = max(len(r) for r in raw_rows)
                if col_count < 2:
                    continue

                total_cells = sum(len(r) for r in raw_rows)
                nonempty_cells = sum(
                    1 for r in raw_rows for c in r if str(c or "").strip()
                )
                if nonempty_cells < 3 or (nonempty_cells / max(1, total_cells)) < 0.25:
                    continue

                bbox = [float(v) for v in tbl.bbox]
                md_text = _format_table_markdown(raw_rows)
                if not md_text:
                    continue

                math_cell_typst: dict[str, dict[str, str]] = {}
                math_cell_c5a_flags: dict[str, dict[str, Any]] = {}
                clean_rows = [
                    [re.sub(r"\s+", " ", str(c or "")).strip() for c in r]
                    for r in raw_rows
                ]
                if hasattr(tbl, "rows"):
                    try:
                        tbl_rows = list(tbl.rows)
                    except Exception:
                        tbl_rows = []
                    for r_idx, row_obj in enumerate(tbl_rows):
                        cells_geom = getattr(row_obj, "cells", None) or []
                        for c_idx, cell_rect in enumerate(cells_geom):
                            if not cell_rect or len(cell_rect) != 4:
                                continue
                            c_txt = clean_rows[r_idx][c_idx] if r_idx < len(clean_rows) and c_idx < len(clean_rows[r_idx]) else ""
                            if _table_cell_needs_native_math(page, list(cell_rect), c_txt, is_header=(r_idx == 0)):
                                c5a_cell_ft: dict[str, Any] = {}
                                ct, cf = reconstruct_region_to_typst_math(
                                    page,
                                    [float(v) for v in cell_rect],
                                    prefiltered_hbars=hbars,
                                    body_font_size=body_font_size,
                                    block_id=f"tblft_{r_idx}_{c_idx}",
                                    guard_diagnostics_out=c5a_cell_ft,
                                )
                                if ct:
                                    math_cell_typst[f"{r_idx},{c_idx}"] = {
                                        "typst": ct,
                                        "fallback_text": cf or c_txt,
                                    }
                                elif c5a_cell_ft.get("intercepted"):
                                    math_cell_c5a_flags[f"{r_idx},{c_idx}"] = c5a_cell_ft

                extracted.append(
                    {
                        "kind": "table",
                        "bbox": bbox,
                        "source_text": md_text,
                        "rows": clean_rows,
                        "row_count": len(clean_rows),
                        "col_count": col_count,
                        "has_header_row": True,
                        "math_cell_assets": {},
                        "math_cell_typst": math_cell_typst,
                        "math_cell_c5a_flags": math_cell_c5a_flags,
                    }
                )

        # Supplement with segmented horizontal-rule tables (borderless modern reports/guides)
        if page_drawings is not None and page_dict is not None:
            pw_local = float(page.rect.width)
            ph_local = float(page.rect.height)
            rule_tables = _detect_horizontal_rule_tables(
                page_drawings,
                page_dict,
                pw_local,
                exclude_bboxes=[t["bbox"] for t in extracted],
            )
            extracted.extend(rule_tables)
            ws_tables = _detect_whitespace_tables(
                page,
                page_dict,
                page_drawings,
                pw_local,
                ph_local,
                body_font_size,
                exclude_bboxes=[t["bbox"] for t in extracted],
                prefiltered_hbars=hbars,
            )
            extracted.extend(ws_tables)
        return extracted

    def extract(
        self,
        source_path: str | Path,
        workspace_dir: str | Path,
        pages: list[int] | None = None,
        doc_id: str | None = None,
        ocr_mode: str = "auto",
        ocr_lang: str = "eng",
        ocr_dpi: int = 300,
        ocr_min_conf: float = 70.0,
    ) -> DocumentIR:
        if ocr_mode not in ("auto", "force", "off"):
            raise ValueError(f"Invalid ocr_mode: {ocr_mode!r}. Expected 'auto', 'force', or 'off'.")

        src = Path(source_path).expanduser().resolve()
        if not src.exists() or not src.is_file():
            raise FileNotFoundError(f"Source PDF not found: {src}")

        report = self.inspect(src)
        resolved_doc_id = doc_id or make_doc_id(src, report.source_sha256)
        workspace = Path(workspace_dir).expanduser().resolve()
        assets_dir = workspace / "temp" / resolved_doc_id / "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)

        selected_pages = sorted(set(pages)) if pages else list(range(1, report.page_count + 1))
        ocr_dep_set = {p for p in report.ocr_dependent_pages if p in selected_pages}

        # Build ChapterInfo list scoped to selected pages (preserving Phase 2 detection metadata)
        chapter_infos: list[ChapterInfo] = []
        for ch in report.chapters:
            if any(ch["start_page"] <= p <= ch["end_page"] for p in selected_pages):
                ch_pages = [p for p in selected_pages if ch["start_page"] <= p <= ch["end_page"]]
                chapter_infos.append(
                    ChapterInfo(
                        chapter_id=ch["chapter_id"],
                        title=ch["title"],
                        translated_title=None,
                        order_index=len(chapter_infos),
                        start_page=min(ch_pages),
                        end_page=max(ch_pages),
                        status="pending",
                        detection_source=str(ch.get("detection_source", "unknown")),
                        confidence=float(ch.get("confidence", 1.0)),
                        heading_level=int(ch.get("heading_level", 1)),
                        start_block_id=None,
                        end_block_id=None,
                        validation_status="unchecked",
                        metadata=dict(ch.get("metadata") or {}),
                    )
                )
        if not chapter_infos:
            chapter_infos.append(
                ChapterInfo(
                    chapter_id="ch_001",
                    title=report.title,
                    translated_title=None,
                    order_index=0,
                    start_page=min(selected_pages),
                    end_page=max(selected_pages),
                    status="pending",
                    detection_source="fallback_single",
                    confidence=0.50,
                    heading_level=1,
                    start_block_id=None,
                    end_block_id=None,
                    validation_status="unchecked",
                    metadata={},
                )
            )

        def _chapter_for_page(p_num: int) -> str:
            for ch in chapter_infos:
                if ch.start_page <= p_num <= ch.end_page:
                    return ch.chapter_id
            return chapter_infos[0].chapter_id

        # Map TOC titles by page for heading boost
        toc_by_page: dict[int, list[tuple[int, str]]] = {}
        for entry in report.toc_entries:
            toc_by_page.setdefault(entry["page"], []).append(
                (entry["level"], entry["title"].strip().lower())
            )

        doc = fitz.open(str(src))
        try:
            body_font_size = self._compute_body_font_size(doc, selected_pages)
            running_headers, running_footers = self._detect_repeating_headers_footers(doc, selected_pages)

            blocks: list[ContentBlock] = []
            block_counter = 0
            section_counter = 0
            imath_counter = [0]
            current_section_id = "sec_000"
            active_chapter_idx = 0
            frontmatter_chapter_created = any(ch.chapter_id == "ch_000" for ch in chapter_infos)

            ocr_pages_processed: list[int] = []
            ocr_pages_unprocessed: list[int] = []
            ocr_blocks_count = 0
            ocr_confidences: list[float] = []
            ocr_min_conf_seen: float | None = None
            manual_review_block_ids: list[str] = []
            ocr_engine_used: str | None = None

            def _chapter_title_matches(text: str, ch_title: str) -> bool:
                nt = re.sub(r"\s+", " ", (text or "")).strip().lower()
                nc = re.sub(r"\s+", " ", (ch_title or "")).strip().lower()
                if not nt or not nc:
                    return False
                if nt == nc:
                    return True
                if len(nc) >= 5 and (nc in nt or nt in nc) and abs(len(nt) - len(nc)) <= 40:
                    return True
                return False

            def _dest_top_down_y(ch_obj: ChapterInfo, page_height: float) -> float | None:
                cmeta = ch_obj.metadata or {}
                dy = cmeta.get("dest_y")
                if dy is None:
                    return None
                dk = cmeta.get("dest_kind")
                # PyMuPDF named destinations (kind=4) store PDF bottom-up y; GoTo (kind=1) stores top-down y
                if dk == 4:
                    return max(0.0, min(page_height, page_height - float(dy)))
                return max(0.0, min(page_height, float(dy)))

            for page_num in selected_pages:
                page = doc[page_num - 1]
                pw = float(page.rect.width)
                ph = float(page.rect.height)

                # Phase 4 OCR routing: handle scanned/mixed pages cleanly without touching digital pages
                if ocr_mode == "off" and page_num in ocr_dep_set:
                    ocr_pages_unprocessed.append(page_num)
                    del page
                    try:
                        fitz.TOOLS.store_shrink(100)
                    except Exception:
                        pass
                    continue

                run_ocr_on_page = (ocr_mode == "force") or (ocr_mode == "auto" and page_num in ocr_dep_set)
                if run_ocr_on_page:
                    from processors.ocr import segment_and_ocr_page

                    ocr_res = segment_and_ocr_page(
                        page,
                        page_num,
                        assets_dir,
                        dpi=ocr_dpi,
                        lang=ocr_lang,
                        low_conf_threshold=ocr_min_conf,
                        force=(ocr_mode == "force"),
                    )
                    ocr_pages_processed.append(page_num)
                    raw_ocr_blocks = list(ocr_res.get("blocks") or [])

                    # Advance chapter cursor if an upcoming chapter starts on or before this page
                    while (
                        active_chapter_idx + 1 < len(chapter_infos)
                        and chapter_infos[active_chapter_idx + 1].start_page < page_num
                    ):
                        active_chapter_idx += 1

                    ocr_transitions: dict[int, int] = {}
                    for next_ch_idx in range(active_chapter_idx + 1, len(chapter_infos)):
                        if chapter_infos[next_ch_idx].start_page != page_num:
                            continue
                        ch_title = chapter_infos[next_ch_idx].title
                        found_pos: int | None = None
                        for o_idx, ob in enumerate(raw_ocr_blocks):
                            if _chapter_title_matches(str(ob.get("source_text") or ""), ch_title):
                                found_pos = o_idx
                                break
                        if found_pos is None and raw_ocr_blocks:
                            found_pos = 0
                        if found_pos is not None and found_pos not in ocr_transitions:
                            ocr_transitions[found_pos] = next_ch_idx

                    for o_idx, ob in enumerate(raw_ocr_blocks):
                        if o_idx in ocr_transitions:
                            active_chapter_idx = ocr_transitions[o_idx]
                        chapter_id = chapter_infos[active_chapter_idx].chapter_id

                        block_counter += 1
                        block_id = f"blk_{block_counter:04d}"
                        order_index = len(blocks)

                        btype = str(ob.get("block_type") or "paragraph")
                        src_text = str(ob.get("source_text") or "")
                        asset_path = ob.get("asset_path")
                        fmt: dict[str, Any] = dict(ob.get("formatting") or {})
                        if ob.get("bbox") is not None and "bbox" not in fmt:
                            fmt["bbox"] = [round(float(v), 2) for v in ob["bbox"]]
                        elif isinstance(fmt.get("bbox"), list):
                            fmt["bbox"] = [round(float(v), 2) for v in fmt["bbox"]]
                        fmt.setdefault("is_ocr", True)
                        fmt.setdefault("ocr_engine", "tesseract")
                        fmt.setdefault("ocr_dpi", ocr_dpi)

                        if fmt.get("ocr_engine"):
                            ocr_engine_used = str(fmt["ocr_engine"])
                        ocr_blocks_count += 1

                        conf_val = fmt.get("ocr_confidence")
                        if isinstance(conf_val, (int, float)):
                            ocr_confidences.append(float(conf_val))
                        min_val = fmt.get("ocr_min_confidence")
                        if isinstance(min_val, (int, float)):
                            mf = float(min_val)
                            ocr_min_conf_seen = mf if ocr_min_conf_seen is None else min(ocr_min_conf_seen, mf)
                        if fmt.get("manual_review_required"):
                            manual_review_block_ids.append(block_id)

                        if btype == "heading":
                            section_counter += 1
                            current_section_id = f"sec_{section_counter:03d}"
                            fmt.setdefault("heading_level", 2)
                        elif btype == "list":
                            fmt.setdefault(
                                "list_style",
                                "ordered" if _ORDERED_LIST_START_RE.match(src_text) else "unordered",
                            )

                        if btype in ("figure", "image", "equation", "code", "header", "footer") or not src_text.strip():
                            t_status = "skipped"
                        else:
                            t_status = "pending"

                        refs = extract_references(src_text) if src_text.strip() else []
                        blocks.append(
                            ContentBlock(
                                block_id=block_id,
                                order_index=order_index,
                                block_type=btype,
                                chapter_id=chapter_id,
                                section_id=current_section_id,
                                source_page=page_num,
                                source_text=src_text,
                                asset_path=str(asset_path) if asset_path else None,
                                translated_text=None,
                                formatting=fmt,
                                references=refs,
                                translation_status=t_status,
                                validation_status="unchecked",
                                notes=ob.get("notes"),
                            )
                        )

                    del ocr_res, raw_ocr_blocks, page
                    try:
                        fitz.TOOLS.store_shrink(100)
                    except Exception:
                        pass
                    gc.collect()
                    continue

                try:
                    page_drawings = page.get_drawings()
                except Exception:
                    page_drawings = []
                pdict = page.get_text("dict")

                # 1. Tables (PyMuPDF + horizontal-rule + whitespace-aligned tables, native Typst math cells)
                tables = self._extract_page_tables(
                    page,
                    assets_dir=assets_dir,
                    page_num=page_num,
                    page_drawings=page_drawings,
                    page_dict=pdict,
                    body_font_size=body_font_size,
                )
                table_bboxes = [t["bbox"] for t in tables]
                code_box_rects = _detect_code_box_rects(page_drawings, pdict, pw, table_bboxes)

                # 2. Images & vector figures (excluding tables & code container boxes)
                extracted_images = extract_page_images(
                    doc=doc,
                    page=page,
                    page_num=page_num,
                    assets_dir=assets_dir,
                    exclude_bboxes=table_bboxes + code_box_rects,
                )

                # Drop false `find_tables()` hits mostly contained inside a confirmed vector diagram
                # so diagram boxes aren't duplicated as `table` blocks alongside the cropped figure.
                vector_crop_bboxes = [
                    img.bbox for img in extracted_images if img.source_type == "vector_crop"
                ]
                if vector_crop_bboxes and tables:
                    tables = [
                        t
                        for t in tables
                        if not any(_bbox_overlap_ratio(t["bbox"], vb) >= 0.70 for vb in vector_crop_bboxes)
                    ]
                    table_bboxes = [t["bbox"] for t in tables]

                image_bboxes = [img.bbox for img in extracted_images]

                # 2b. Unified Code Containers, Stat Card Grids, Callout Boxes, Bullet Dots & Checkboxes
                container_items, consumed_container_bboxes, dot_rects, checkbox_rects = _extract_visual_containers_and_dots(
                    page_drawings,
                    pdict,
                    page_width=pw,
                    page_height=ph,
                    body_font_size=body_font_size,
                    table_bboxes=table_bboxes,
                    vector_crop_bboxes=vector_crop_bboxes,
                    code_box_rects=code_box_rects,
                )

                # 3. Remaining unconsumed Text blocks
                raw_text_items: list[dict[str, Any]] = list(container_items)
                caption_candidates: list[dict[str, Any]] = []

                def _line_in_consumed(ln_bbox: list[float]) -> bool:
                    cx = (float(ln_bbox[0]) + float(ln_bbox[2])) / 2.0
                    cy = (float(ln_bbox[1]) + float(ln_bbox[3])) / 2.0
                    for cb in consumed_container_bboxes:
                        if cb[0] - 2.0 <= cx <= cb[2] + 2.0 and cb[1] - 1.5 <= cy <= cb[3] + 1.5:
                            return True
                    for tb in table_bboxes:
                        if tb[0] - 2.0 <= cx <= tb[2] + 2.0 and tb[1] - 1.5 <= cy <= tb[3] + 1.5:
                            return True
                    return False

                for b_dict in pdict.get("blocks", []):
                    if b_dict.get("type") != 0:
                        continue
                    bbox = [float(v) for v in b_dict.get("bbox", [0.0, 0.0, 0.0, 0.0])]
                    # Skip text already captured inside an extracted table
                    if any(_bbox_overlap_ratio(bbox, tb) > 0.55 for tb in table_bboxes):
                        continue
                    # Skip text embedded inside a vector crop diagram
                    if any(
                        img.source_type == "vector_crop" and _bbox_overlap_ratio(bbox, img.bbox) > 0.65
                        for img in extracted_images
                    ):
                        continue

                    lines = [
                        ln
                        for ln in b_dict.get("lines", [])
                        if not (ln.get("bbox") and _line_in_consumed(list(ln["bbox"])))
                    ]
                    if not lines:
                        continue
                    raw_lines_text: list[str] = []
                    total_chars = 0
                    bold_chars = 0
                    italic_chars = 0
                    mono_chars = 0
                    weighted_font_size = 0.0

                    for ln in lines:
                        ln_parts: list[str] = []
                        for sp in ln.get("spans", []):
                            stxt = str(sp.get("text", ""))
                            ln_parts.append(stxt)
                            n_ch = len(stxt.strip())
                            if n_ch <= 0:
                                continue
                            total_chars += n_ch
                            sz = float(sp.get("size", body_font_size))
                            weighted_font_size += sz * n_ch
                            flags = int(sp.get("flags", 0))
                            font_name = str(sp.get("font", ""))
                            if (flags & 16) or ("bold" in font_name.lower()) or ("black" in font_name.lower()):
                                bold_chars += n_ch
                            if (flags & 2) or ("italic" in font_name.lower()) or ("oblique" in font_name.lower()):
                                italic_chars += n_ch
                            if _MONOSPACE_FONT_RE.search(font_name):
                                mono_chars += n_ch
                        raw_lines_text.append("".join(ln_parts))

                    if total_chars == 0:
                        continue

                    avg_font_size = weighted_font_size / total_chars
                    is_bold = (bold_chars / total_chars) >= 0.65
                    is_italic = (italic_chars / total_chars) >= 0.65
                    is_mono = (mono_chars / total_chars) >= 0.70

                    preserve_nl = is_mono or (
                        len(raw_lines_text) > 1
                        and sum(1 for ln in raw_lines_text if _LIST_ITEM_RE.match(ln)) >= 2
                    )
                    text = _clean_joined_lines(raw_lines_text, preserve_newlines=preserve_nl)
                    if not text:
                        continue

                    # Prefix visual checkbox or bullet dot marker drawn to the left of the text block
                    has_checkbox_marker = False
                    if not is_mono and not _LIST_ITEM_RE.match(text):
                        for cb in checkbox_rects:
                            ccy = (cb[1] + cb[3]) / 2.0
                            if (
                                cb[2] <= bbox[0] + 2.0
                                and (bbox[0] - cb[2]) <= 26.0
                                and (bbox[1] - 3.0) <= ccy <= (bbox[3] + 3.0)
                            ):
                                has_checkbox_marker = True
                                break
                        if has_checkbox_marker:
                            text = f"☐ {text}"
                        else:
                            has_dot_bullet = False
                            for db in dot_rects:
                                dcy = (db[1] + db[3]) / 2.0
                                if (
                                    db[2] <= bbox[0] + 2.0
                                    and (bbox[0] - db[2]) <= 20.0
                                    and (bbox[1] - 3.0) <= dcy <= (bbox[3] + 3.0)
                                ):
                                    has_dot_bullet = True
                                    break
                            if has_dot_bullet:
                                text = f"• {text}"

                    sig = _normalize_margin_signature(text)
                    sig_words = sig.split()
                    sig_pref = f"PREFIX:{' '.join(sig_words[:4])}" if len(sig_words) >= 4 else ""
                    is_top_margin = bbox[3] <= ph * 0.10
                    is_bottom_margin = bbox[1] >= ph * 0.90
                    bw = max(0.1, bbox[2] - bbox[0])
                    bh = max(0.1, bbox[3] - bbox[1])
                    is_side_stamp = (
                        (bbox[2] <= pw * 0.08 or bbox[0] >= pw * 0.92)
                        and bh > bw * 4.0
                    )
                    is_first_page_footer_bar = (
                        page_num == 1
                        and bbox[1] >= ph * 0.93
                        and "@" in text
                        and "." not in text
                        and len(text) <= 140
                    )
                    is_margin = (
                        (is_top_margin and (sig in running_headers or (sig_pref in running_headers) or bool(_PAGE_NUMBER_RE.match(text))))
                        or (is_bottom_margin and (sig in running_footers or bool(_PAGE_NUMBER_RE.match(text))))
                        or is_side_stamp
                        or is_first_page_footer_bar
                    )

                    item = {
                        "kind": "text",
                        "bbox": bbox,
                        "text": text,
                        "raw_block": dict(b_dict, lines=lines),
                        "avg_font_size": round(avg_font_size, 2),
                        "is_bold": is_bold,
                        "is_italic": is_italic,
                        "is_mono": is_mono,
                        "is_top_margin": is_top_margin,
                        "is_bottom_margin": is_bottom_margin or is_side_stamp or is_first_page_footer_bar,
                        "is_margin": is_margin,
                    }
                    raw_text_items.append(item)
                    if not is_margin and _CAPTION_RE.match(text):
                        caption_candidates.append({"text": text, "bbox": bbox, "item_ref": item})

                # Merge multi-line heading/title blocks split across consecutive PDF blocks
                page_toc_titles = [t for _, t in toc_by_page.get(page_num, [])]
                raw_text_items = _merge_multiline_heading_items(
                    raw_text_items,
                    body_font_size=body_font_size,
                    toc_titles_lower=page_toc_titles,
                )

                prefiltered_hbars = filter_fraction_bar_drawings(page_drawings)

                # Detach equation denominators/rows glued by PyMuPDF onto adjacent prose or table headers
                raw_text_items = split_glued_equation_lines(
                    raw_text_items,
                    page_width=pw,
                    body_font_size=body_font_size,
                )

                # Detect 2-column gutter before overlapping prose & equation merging
                pre_two_col, pre_gutter_x, _ = _detect_two_column_layout(raw_text_items, pw, page_height=ph)

                # Reassemble prose paragraphs split into vertically overlapping blocks by tall inline math
                raw_text_items = merge_overlapping_prose_items(
                    raw_text_items,
                    page_width=pw,
                    body_font_size=body_font_size,
                    is_two_col=pre_two_col,
                    gutter_x=pre_gutter_x,
                )

                # Reassemble consecutive single-line prose blocks & list continuations
                raw_text_items = _merge_split_prose_lines(
                    raw_text_items,
                    page_width=pw,
                    body_font_size=body_font_size,
                    is_two_col=pre_two_col,
                    gutter_x=pre_gutter_x,
                )

                # Merge spatially fragmented LaTeX/PDF 2D equation blocks into unified regions
                raw_text_items = merge_fragmented_equation_items(
                    raw_text_items,
                    page_width=pw,
                    body_font_size=body_font_size,
                    page_drawings=prefiltered_hbars,
                    is_two_col=pre_two_col,
                    gutter_x=pre_gutter_x,
                )

                # Extract & attach small inline UI icons (12-24pt, e.g. Slide 4 Quality Gates)
                extracted_icons = extract_page_icons(
                    doc=doc,
                    page=page,
                    page_num=page_num,
                    assets_dir=assets_dir,
                    exclude_bboxes=table_bboxes + code_box_rects + vector_crop_bboxes,
                )
                if extracted_icons:
                    _attach_icons_to_text_items(extracted_icons, raw_text_items)
                page_display_list: fitz.DisplayList | None = None

                # Identify y-coordinate of the first TOC chapter heading on page 1 so pre-chapter
                # cover title/subtitle blocks are tagged as document front matter, not fake chapter headings.
                first_toc_heading_y: float | None = None
                if page_num == 1 and page_toc_titles:
                    for it in raw_text_items:
                        if it.get("is_margin"):
                            continue
                        tl = it["text"].strip().lower()
                        if any(tt and (tt == tl or (len(tt) >= 6 and tt in tl)) for tt in page_toc_titles):
                            y0 = float(it["bbox"][1])
                            if first_toc_heading_y is None or y0 < first_toc_heading_y:
                                first_toc_heading_y = y0

                # Combine all page elements, detect two-column layout, link captions column-aware, and sort
                page_elements: list[dict[str, Any]] = []
                page_elements.extend(raw_text_items)
                page_elements.extend(tables)
                for img in extracted_images:
                    page_elements.append({"kind": "image", "bbox": img.bbox, "image": img})

                is_two_col, gutter_x, printable_w = _detect_two_column_layout(page_elements, pw, page_height=ph)
                _link_images_to_captions_column_aware(
                    extracted_images,
                    caption_candidates,
                    is_two_col=is_two_col,
                    gutter_x=gutter_x,
                    printable_w=printable_w,
                )

                ordered_elements = _sort_items_reading_order(page_elements, pw, page_height=ph)
                cover_title_assigned = False

                # Align mid-page chapter transitions to each chapter's actual heading position
                # (or TOC dest y-coordinate) so tail blocks of chapter N-1 on chapter N's start_page
                # stay in chapter N-1 instead of polluting chapter N.
                upcoming_on_page = [
                    idx
                    for idx in range(active_chapter_idx + 1, len(chapter_infos))
                    if chapter_infos[idx].start_page == page_num
                ]
                transition_at_elem_idx: dict[int, int] = {}
                for next_ch_idx in upcoming_on_page:
                    next_ch = chapter_infos[next_ch_idx]
                    found_pos: int | None = None
                    # 1. Exact/fuzzy match against TOC chapter title on this page
                    for e_idx, el in enumerate(ordered_elements):
                        if el.get("kind") == "text" and not el.get("is_margin"):
                            if _chapter_title_matches(el.get("text", ""), next_ch.title):
                                found_pos = e_idx
                                break
                    # 2. Fallback to TOC destination top-down y-coordinate
                    if found_pos is None:
                        target_y = _dest_top_down_y(next_ch, ph)
                        if target_y is not None:
                            for e_idx, el in enumerate(ordered_elements):
                                if not el.get("is_margin") and float(el["bbox"][1]) >= target_y - 12.0:
                                    found_pos = e_idx
                                    break
                    # 3. Fallback to first non-margin element on page
                    if found_pos is None:
                        for e_idx, el in enumerate(ordered_elements):
                            if not el.get("is_margin"):
                                found_pos = e_idx
                                break
                    if found_pos is not None and found_pos not in transition_at_elem_idx:
                        transition_at_elem_idx[found_pos] = next_ch_idx

                # If a page has no explicit transition yet but is past an upcoming chapter's start_page
                # (e.g. due to partial --pages slice), advance cleanly.
                while (
                    active_chapter_idx + 1 < len(chapter_infos)
                    and chapter_infos[active_chapter_idx + 1].start_page < page_num
                ):
                    active_chapter_idx += 1

                # Emit canonical ContentBlock objects
                for e_idx, elem in enumerate(ordered_elements):
                    if e_idx in transition_at_elem_idx:
                        active_chapter_idx = transition_at_elem_idx[e_idx]
                    chapter_id = chapter_infos[active_chapter_idx].chapter_id

                    block_counter += 1
                    block_id = f"blk_{block_counter:04d}"
                    order_index = len(blocks)
                    bbox = [round(v, 2) for v in elem["bbox"]]

                    if elem["kind"] == "image":
                        img: ExtractedImage = elem["image"]
                        btype = "figure" if img.linked_caption_text else "image"
                        img_fmt: dict[str, Any] = {
                            "bbox": bbox,
                            "width": img.width,
                            "height": img.height,
                            "aspect_ratio": img.aspect_ratio,
                            "source_type": img.source_type,
                            "linked_caption": img.linked_caption_text,
                        }
                        if img.composited_xrefs:
                            img_fmt["composited_xrefs"] = list(img.composited_xrefs)
                            img_fmt["has_scrim_overlay"] = True
                        blocks.append(
                            ContentBlock(
                                block_id=block_id,
                                order_index=order_index,
                                block_type=btype,
                                chapter_id=chapter_id,
                                section_id=current_section_id,
                                source_page=page_num,
                                source_text="",
                                asset_path=img.asset_path,
                                translated_text=None,
                                formatting=img_fmt,
                                references=[],
                                translation_status="skipped",
                                validation_status="unchecked",
                                notes=f"Visual asset preserved from source PDF ({img.source_type})",
                            )
                        )
                        continue

                    if elem["kind"] == "table":
                        src_text = elem["source_text"]
                        tbl_fmt: dict[str, Any] = {
                            "bbox": bbox,
                            "row_count": elem["row_count"],
                            "col_count": elem["col_count"],
                            "source_row_count": elem["row_count"],
                            "source_col_count": elem["col_count"],
                            "has_header_row": bool(elem.get("has_header_row", True)),
                            "table_rows": elem["rows"],
                        }
                        if elem.get("math_cell_assets"):
                            tbl_fmt["math_cell_assets"] = elem["math_cell_assets"]
                        if elem.get("math_cell_typst"):
                            tbl_fmt["math_cell_typst"] = elem["math_cell_typst"]
                        if elem.get("math_cell_c5a_flags"):
                            tbl_fmt["math_cell_c5a_flags"] = elem["math_cell_c5a_flags"]
                        blocks.append(
                            ContentBlock(
                                block_id=block_id,
                                order_index=order_index,
                                block_type="table",
                                chapter_id=chapter_id,
                                section_id=current_section_id,
                                source_page=page_num,
                                source_text=src_text,
                                asset_path=None,
                                translated_text=None,
                                formatting=tbl_fmt,
                                references=extract_references(src_text),
                                translation_status="pending",
                                validation_status="unchecked",
                                notes=None,
                            )
                        )
                        continue

                    # Text element classification
                    text = elem["text"]
                    avg_sz = elem["avg_font_size"]
                    is_bold = elem["is_bold"]
                    is_italic = elem["is_italic"]
                    is_mono = elem["is_mono"]
                    refs = extract_references(text)

                    base_fmt: dict[str, Any] = {
                        "bbox": bbox,
                        "font_size": avg_sz,
                        "is_bold": is_bold,
                        "is_italic": is_italic,
                    }
                    if elem.get("is_card"):
                        base_fmt["is_card"] = True
                        base_fmt["card_grid_cols"] = int(elem.get("card_grid_cols", 1) or 1)
                        if elem.get("card_title"):
                            base_fmt["card_title"] = elem["card_title"]
                    if elem.get("is_callout"):
                        base_fmt["is_callout"] = True
                    if elem.get("is_code_box"):
                        base_fmt["is_code_box"] = True
                    if elem.get("leading_icon_asset"):
                        base_fmt["leading_icon_asset"] = elem["leading_icon_asset"]
                    if elem.get("leading_icon_pt"):
                        base_fmt["leading_icon_pt"] = elem["leading_icon_pt"]
                    if elem.get("leading_icon_assets"):
                        base_fmt["leading_icon_assets"] = list(elem["leading_icon_assets"])
                    if elem.get("line_icons"):
                        base_fmt["line_icons"] = list(elem["line_icons"])

                    # A. Running headers & footers
                    if elem["is_margin"]:
                        btype = "header" if elem["is_top_margin"] else "footer"
                        blocks.append(
                            ContentBlock(
                                block_id=block_id,
                                order_index=order_index,
                                block_type=btype,
                                chapter_id=chapter_id,
                                section_id=current_section_id,
                                source_page=page_num,
                                source_text=text,
                                asset_path=None,
                                translated_text=None,
                                formatting=base_fmt,
                                references=refs,
                                translation_status="skipped",
                                validation_status="unchecked",
                                notes=f"Running {btype} excluded from body translation",
                            )
                        )
                        continue

                    # B. Mathematical content detection & native Typst math reconstruction on digital pages
                    math_analysis = elem.get("math_analysis") or analyze_text_block_math(
                        elem["raw_block"],
                        page_width=pw,
                        body_font_size=body_font_size,
                        page_drawings=page_drawings,
                    )
                    if math_analysis.is_equation_block:
                        base_fmt["math_reasons"] = math_analysis.reasons
                        if math_analysis.equation_number:
                            base_fmt["equation_number"] = math_analysis.equation_number

                        c5a_diag: dict[str, Any] = {}
                        typst_expr, fallback_txt = reconstruct_block_to_typst_math(
                            elem["raw_block"],
                            page=page,
                            prefiltered_hbars=prefiltered_hbars,
                            body_font_size=body_font_size,
                            block_id=block_id,
                            guard_diagnostics_out=c5a_diag,
                        )
                        if not typst_expr and not c5a_diag.get("intercepted"):
                            typst_expr, fallback_txt = reconstruct_region_to_typst_math(
                                page,
                                [bbox[0] - 2.0, bbox[1] - 2.0, bbox[2] + 2.0, bbox[3] + 2.0],
                                prefiltered_hbars=prefiltered_hbars,
                                body_font_size=body_font_size,
                                block_id=block_id,
                                guard_diagnostics_out=c5a_diag,
                            )
                        if c5a_diag.get("intercepted"):
                            base_fmt["c5a_guard"] = c5a_diag
                        if typst_expr:
                            base_fmt["math_mode"] = "typst"
                            base_fmt["math_typst"] = typst_expr
                            set_math_status(
                                base_fmt,
                                MathStatus.NATIVE_UNVERIFIED,
                                requires_verification=True,
                            )
                            blocks.append(
                                ContentBlock(
                                    block_id=block_id,
                                    order_index=order_index,
                                    block_type="equation",
                                    chapter_id=chapter_id,
                                    section_id=current_section_id,
                                    source_page=page_num,
                                    source_text=fallback_txt or text,
                                    asset_path=None,
                                    translated_text=None,
                                    formatting=base_fmt,
                                    references=refs,
                                    translation_status="skipped",
                                    validation_status="unchecked",
                                    notes="Structured math equation (typst) preserved verbatim per STYLE.md",
                                )
                            )
                        else:
                            preserved_text = (fallback_txt or text or "").strip()
                            eq_asset_path: str | None = None
                            valid_bbox = (
                                bbox is not None
                                and len(bbox) == 4
                                and float(bbox[2]) > float(bbox[0])
                                and float(bbox[3]) > float(bbox[1])
                            )
                            base_fmt["source_page"] = page_num
                            if valid_bbox:
                                base_fmt["source_bbox"] = [round(float(c), 2) for c in bbox]
                            if page is not None and assets_dir is not None and valid_bbox:
                                try:
                                    crop_path, crop_w, crop_h = render_equation_crop(
                                        page,
                                        [float(c) for c in bbox],
                                        assets_dir,
                                        block_id,
                                        dpi=300,
                                    )
                                    cp = Path(crop_path)
                                    if cp.exists() and cp.stat().st_size > 0:
                                        eq_asset_path = crop_path
                                        base_fmt["image_width"] = crop_w
                                        base_fmt["image_height"] = crop_h
                                except Exception as exc:
                                    logger.warning(
                                        "Failed source-preserving crop for equation %s (p.%s): %s",
                                        block_id,
                                        page_num,
                                        exc,
                                    )

                            if eq_asset_path is not None:
                                base_fmt["math_mode"] = "image_fallback"
                                fallback_reason = (
                                    f"c5a_ambiguous:{c5a_diag.get('reason') or 'signed_exponent_fail_closed'}"
                                    if c5a_diag.get("intercepted")
                                    else "native_typst_reconstruction_empty"
                                )
                                set_math_status(
                                    base_fmt,
                                    MathStatus.RASTER_FALLBACK,
                                    reason=fallback_reason,
                                    requires_verification=True,
                                )
                                blocks.append(
                                    ContentBlock(
                                        block_id=block_id,
                                        order_index=order_index,
                                        block_type="equation",
                                        chapter_id=chapter_id,
                                        section_id=current_section_id,
                                        source_page=page_num,
                                        source_text=preserved_text or text,
                                        asset_path=eq_asset_path,
                                        translated_text=None,
                                        formatting=base_fmt,
                                        references=refs,
                                        translation_status="skipped",
                                        validation_status="unchecked",
                                        notes=(
                                            "Source-preserving C5a signed-exponent uncertainty crop (OD-4 Option B fail-closed AMBIGUOUS)"
                                            if c5a_diag.get("intercepted")
                                            else "Source-preserving equation raster fallback (native Typst reconstruction empty)"
                                        ),
                                    )
                                )
                            else:
                                base_fmt["math_mode"] = "display"
                                fail_reason = (
                                    f"c5a_ambiguous:{c5a_diag.get('reason') or 'signed_exponent_fail_closed'}:crop_unavailable"
                                    if c5a_diag.get("intercepted")
                                    else "native_typst_reconstruction_empty_and_crop_unavailable"
                                )
                                set_math_status(
                                    base_fmt,
                                    MathStatus.RECONSTRUCTION_FAILED,
                                    reason=fail_reason,
                                    requires_verification=True,
                                )
                                blocks.append(
                                    ContentBlock(
                                        block_id=block_id,
                                        order_index=order_index,
                                        block_type="equation",
                                        chapter_id=chapter_id,
                                        section_id=current_section_id,
                                        source_page=page_num,
                                        source_text=preserved_text or text,
                                        asset_path=None,
                                        translated_text=None,
                                        formatting=base_fmt,
                                        references=refs,
                                        translation_status="skipped",
                                        validation_status="unchecked",
                                        notes="Math reconstruction failed and source crop unavailable; raw source preserved for verification",
                                    )
                                )
                        continue

                    if math_analysis.has_inline_math:
                        base_fmt["math_mode"] = "inline"
                        base_fmt["inline_math_spans"] = math_analysis.inline_math_spans

                    def _apply_inline_math_tokens(*, preserve_list_newlines: bool = False) -> None:
                        nonlocal text, refs, page_display_list
                        if is_mono:
                            return
                        if page_display_list is None:
                            page_display_list = page.get_displaylist()
                        imath_res = extract_inline_math_for_block(
                            elem["raw_block"],
                            page=page,
                            assets_dir=assets_dir,
                            block_id=block_id,
                            body_font_size=body_font_size,
                            page_drawings=page_drawings,
                            imath_counter=imath_counter,
                            prefiltered_hbars=prefiltered_hbars,
                            display_list=page_display_list,
                            preserve_list_newlines=preserve_list_newlines,
                        )
                        if imath_res is not None:
                            text, imath_entries = imath_res
                            base_fmt["math_mode"] = "inline"
                            base_fmt["inline_math"] = imath_entries
                            refs = extract_references(text)

                    # C. Code blocks
                    if is_mono and (elem.get("is_code_box") or len(text) >= 12 or "\n" in text):
                        blocks.append(
                            ContentBlock(
                                block_id=block_id,
                                order_index=order_index,
                                block_type="code",
                                chapter_id=chapter_id,
                                section_id=current_section_id,
                                source_page=page_num,
                                source_text=text,
                                asset_path=None,
                                translated_text=None,
                                formatting=base_fmt,
                                references=refs,
                                translation_status="skipped",
                                validation_status="unchecked",
                                notes="Verbatim source code preserved",
                            )
                        )
                        continue

                    # D. Captions
                    if _CAPTION_RE.match(text):
                        _apply_inline_math_tokens()
                        blocks.append(
                            ContentBlock(
                                block_id=block_id,
                                order_index=order_index,
                                block_type="caption",
                                chapter_id=chapter_id,
                                section_id=current_section_id,
                                source_page=page_num,
                                source_text=text,
                                asset_path=None,
                                translated_text=None,
                                formatting=base_fmt,
                                references=refs,
                                translation_status="pending",
                                validation_status="unchecked",
                                notes=None,
                            )
                        )
                        continue

                    # D2. Pre-chapter cover title / subtitle blocks on page 1 (above first TOC chapter heading)
                    # Assigned to ch_000 Front Matter (not ch_001) and kept translatable as paragraph
                    # so they NEVER trigger chapter_boundary_misaligned or create fake chapter bookmarks.
                    if page_num == 1 and first_toc_heading_y is not None and bbox[3] <= first_toc_heading_y - 4.0:
                        if not frontmatter_chapter_created:
                            fm_ch = ChapterInfo(
                                chapter_id="ch_000",
                                title="Front Matter",
                                translated_title=None,
                                order_index=0,
                                start_page=1,
                                end_page=1,
                                status="pending",
                                detection_source=chapter_infos[0].detection_source,
                                confidence=chapter_infos[0].confidence,
                                heading_level=chapter_infos[0].heading_level,
                                start_block_id=None,
                                end_block_id=None,
                                validation_status="unchecked",
                                metadata={"is_frontmatter": True, "cover_only": True},
                            )
                            chapter_infos.insert(0, fm_ch)
                            for c_i, ch_item in enumerate(chapter_infos):
                                ch_item.order_index = c_i
                            active_chapter_idx += 1
                            transition_at_elem_idx = {k: v + 1 for k, v in transition_at_elem_idx.items()}
                            frontmatter_chapter_created = True

                        norm_report_t = re.sub(r"\s+", " ", report.title or "").strip().lower()
                        norm_cur_t = re.sub(r"\s+", " ", text).strip().lower()
                        is_title_match = bool(norm_report_t and norm_cur_t == norm_report_t)
                        if (not cover_title_assigned) and (is_title_match or avg_sz >= body_font_size * 1.25 or is_bold):
                            base_fmt["is_document_title"] = True
                            cover_title_assigned = True
                        else:
                            base_fmt["is_document_subtitle"] = True
                        blocks.append(
                            ContentBlock(
                                block_id=block_id,
                                order_index=order_index,
                                block_type="paragraph",
                                chapter_id="ch_000",
                                section_id=current_section_id,
                                source_page=page_num,
                                source_text=text,
                                asset_path=None,
                                translated_text=None,
                                formatting=base_fmt,
                                references=refs,
                                translation_status="pending",
                                validation_status="unchecked",
                                notes="Document cover title/subtitle block",
                            )
                        )
                        continue

                    # D3. Page-1 frontmatter cover title/subtitle when ch_000 was inferred by heading_pattern
                    if (
                        page_num == 1
                        and chapter_id == "ch_000"
                        and not elem.get("is_card")
                        and not elem.get("is_callout")
                        and (not cover_title_assigned or len(text) <= 220)
                        and avg_sz >= body_font_size * 1.25
                        and len(text) <= 220
                        and not text.endswith(".")
                    ):
                        if not cover_title_assigned:
                            base_fmt["is_document_title"] = True
                            cover_title_assigned = True
                        else:
                            base_fmt["is_document_subtitle"] = True
                        _apply_inline_math_tokens()
                        blocks.append(
                            ContentBlock(
                                block_id=block_id,
                                order_index=order_index,
                                block_type="paragraph",
                                chapter_id="ch_000",
                                section_id=current_section_id,
                                source_page=page_num,
                                source_text=text,
                                asset_path=None,
                                translated_text=None,
                                formatting=base_fmt,
                                references=refs,
                                translation_status="pending",
                                validation_status="unchecked",
                                notes="Document cover title/subtitle block",
                            )
                        )
                        continue

                    # E. Headings (font size / bold heuristics + TOC alignment; guarded against cards/callouts/metrics)
                    toc_match_level: int | None = None
                    text_lower = text.strip().lower()
                    for lvl, toc_t in toc_by_page.get(page_num, []):
                        if toc_t and (toc_t == text_lower or toc_t in text_lower or text_lower in toc_t):
                            toc_match_level = max(1, min(4, lvl))
                            break

                    skip_heading = bool(
                        elem.get("is_card")
                        or elem.get("is_callout")
                        or _METRIC_ONLY_RE.match(text)
                        or len(text) > 130
                        or text.count(". ") >= 1
                    )
                    is_heading = False
                    heading_level = 2
                    if not skip_heading:
                        if toc_match_level is not None and len(text) <= 220:
                            is_heading = True
                            heading_level = toc_match_level
                        elif avg_sz >= body_font_size * 1.18 and len(text) <= 220 and not text.endswith("."):
                            is_heading = True
                            if avg_sz >= body_font_size * 1.60:
                                heading_level = 1
                            elif avg_sz >= body_font_size * 1.32:
                                heading_level = 2
                            else:
                                heading_level = 3
                        elif (
                            is_bold
                            and avg_sz >= body_font_size * 1.03
                            and len(text) <= 130
                            and "\n" not in text
                            and not text.endswith(".")
                            and not _LIST_ITEM_RE.match(text)
                        ):
                            is_heading = True
                            heading_level = 3

                    if is_heading:
                        section_counter += 1
                        current_section_id = f"sec_{section_counter:03d}"
                        base_fmt["heading_level"] = heading_level
                        blocks.append(
                            ContentBlock(
                                block_id=block_id,
                                order_index=order_index,
                                block_type="heading",
                                chapter_id=chapter_id,
                                section_id=current_section_id,
                                source_page=page_num,
                                source_text=text,
                                asset_path=None,
                                translated_text=None,
                                formatting=base_fmt,
                                references=refs,
                                translation_status="pending",
                                validation_status="unchecked",
                                notes=None,
                            )
                        )
                        continue

                    # F. Footnotes
                    if bbox[1] >= ph * 0.78 and avg_sz <= body_font_size * 0.88 and _FOOTNOTE_START_RE.match(text):
                        _apply_inline_math_tokens()
                        blocks.append(
                            ContentBlock(
                                block_id=block_id,
                                order_index=order_index,
                                block_type="footnote",
                                chapter_id=chapter_id,
                                section_id=current_section_id,
                                source_page=page_num,
                                source_text=text,
                                asset_path=None,
                                translated_text=None,
                                formatting=base_fmt,
                                references=refs,
                                translation_status="pending",
                                validation_status="unchecked",
                                notes=None,
                            )
                        )
                        continue

                    # G. Lists (determine ordered/unordered BEFORE tokenizing inline math)
                    if _LIST_ITEM_RE.match(text):
                        base_fmt["list_style"] = (
                            "ordered" if _ORDERED_LIST_START_RE.match(text) else "unordered"
                        )
                        _apply_inline_math_tokens(preserve_list_newlines=True)
                        blocks.append(
                            ContentBlock(
                                block_id=block_id,
                                order_index=order_index,
                                block_type="list",
                                chapter_id=chapter_id,
                                section_id=current_section_id,
                                source_page=page_num,
                                source_text=text,
                                asset_path=None,
                                translated_text=None,
                                formatting=base_fmt,
                                references=refs,
                                translation_status="pending",
                                validation_status="unchecked",
                                notes=None,
                            )
                        )
                        continue

                    # H. Default: body paragraph
                    _apply_inline_math_tokens()
                    blocks.append(
                        ContentBlock(
                            block_id=block_id,
                            order_index=order_index,
                            block_type="paragraph",
                            chapter_id=chapter_id,
                            section_id=current_section_id,
                            source_page=page_num,
                            source_text=text,
                            asset_path=None,
                            translated_text=None,
                            formatting=base_fmt,
                            references=refs,
                            translation_status="pending",
                            validation_status="unchecked",
                            notes=None,
                        )
                    )

                # Page-by-page streaming memory release for Android/Termux RAM budgets
                page_display_list = None
                del pdict, page_drawings, prefiltered_hbars, raw_text_items, extracted_images, tables, ordered_elements, page
                try:
                    fitz.TOOLS.store_shrink(100)
                except Exception:
                    pass
                if (page_num % 10) == 0:
                    gc.collect()

            _annotate_extraction_telemetry(blocks)

            # Post-OCR chapter refinement: when there is no PDF TOC and OCR processed one or more pages,
            # incorporate chapter headings discovered by OCR (both for pure scanned PDFs that fell back
            # to a single chapter AND mixed PDFs where a chapter heading lives on an OCR'd page).
            if not report.has_toc and ocr_pages_processed and blocks:
                explicit_hits: list[tuple[int, int, str]] = []
                seen_exp_pages: set[int] = set()
                h1_hits: list[tuple[int, int, str]] = []
                seen_h1_pages: set[int] = set()
                ocr_page_set = set(ocr_pages_processed)
                has_ocr_explicit_hit = False

                for b_idx, blk in enumerate(blocks):
                    if blk.block_type != "heading":
                        continue
                    htxt = re.sub(r"\s+", " ", blk.source_text or "").strip()
                    if not htxt or len(htxt) > 150:
                        continue
                    spg = blk.source_page or selected_pages[0]
                    if _CHAPTER_HEADING_RE.match(htxt) and spg not in seen_exp_pages:
                        seen_exp_pages.add(spg)
                        explicit_hits.append((b_idx, spg, htxt))
                        if spg in ocr_page_set:
                            has_ocr_explicit_hit = True
                    if int((blk.formatting or {}).get("heading_level", 2) or 2) == 1 and spg not in seen_h1_pages:
                        seen_h1_pages.add(spg)
                        h1_hits.append((b_idx, spg, htxt))

                is_single_fallback = (
                    len(chapter_infos) == 1 and chapter_infos[0].detection_source == "fallback_single"
                )
                chosen_hits: list[tuple[int, int, str]] = []
                if is_single_fallback:
                    chosen_hits = (
                        explicit_hits
                        if len(explicit_hits) >= 2
                        else (h1_hits if len(h1_hits) >= 2 else [])
                    )
                elif has_ocr_explicit_hit and len(explicit_hits) > len(chapter_infos):
                    chosen_hits = explicit_hits

                if len(chosen_hits) >= 2:
                    det_src = "heading_pattern"
                    det_conf = 0.80 if is_single_fallback else 0.85
                    ch_extra_meta = {"from_ocr": True} if is_single_fallback else {}
                    new_chapters: list[ChapterInfo] = []
                    first_b_idx, first_pg, _ = chosen_hits[0]
                    if first_b_idx > 0 and any(
                        (blocks[k].source_page or first_pg) < first_pg for k in range(first_b_idx)
                    ):
                        new_chapters.append(
                            ChapterInfo(
                                chapter_id="ch_000",
                                title="Front Matter",
                                translated_title=None,
                                order_index=0,
                                start_page=selected_pages[0],
                                end_page=max(selected_pages[0], first_pg - 1),
                                status="pending",
                                detection_source=det_src,
                                confidence=det_conf,
                                heading_level=1,
                                start_block_id=None,
                                end_block_id=None,
                                validation_status="unchecked",
                                metadata={"is_frontmatter": True, **ch_extra_meta},
                            )
                        )
                        for k in range(first_b_idx):
                            blocks[k].chapter_id = "ch_000"
                    for c_i, (start_b_idx, start_pg, h_title) in enumerate(chosen_hits):
                        end_b_idx = chosen_hits[c_i + 1][0] if (c_i + 1 < len(chosen_hits)) else len(blocks)
                        end_pg = (
                            max(start_pg, chosen_hits[c_i + 1][1] - 1)
                            if (c_i + 1 < len(chosen_hits))
                            else selected_pages[-1]
                        )
                        cid = f"ch_{c_i + 1:03d}"
                        new_chapters.append(
                            ChapterInfo(
                                chapter_id=cid,
                                title=h_title,
                                translated_title=None,
                                order_index=len(new_chapters),
                                start_page=start_pg,
                                end_page=end_pg,
                                status="pending",
                                detection_source=det_src,
                                confidence=det_conf,
                                heading_level=1,
                                start_block_id=None,
                                end_block_id=None,
                                validation_status="unchecked",
                                metadata=dict(ch_extra_meta),
                            )
                        )
                        assign_start = 0 if (c_i == 0 and not any(ch.chapter_id == "ch_000" for ch in new_chapters)) else start_b_idx
                        for k in range(assign_start, end_b_idx):
                            blocks[k].chapter_id = cid
                    chapter_infos = new_chapters

            # Populate exact start_page, end_page, start_block_id, end_block_id from assigned blocks
            # (chapters may legitimately share pages when a chapter starts mid-page).
            chapter_blocks_map: dict[str, list[ContentBlock]] = {}
            for blk in blocks:
                chapter_blocks_map.setdefault(blk.chapter_id, []).append(blk)
            for ch in chapter_infos:
                ch_blks = chapter_blocks_map.get(ch.chapter_id, [])
                if ch_blks:
                    ch.start_block_id = ch_blks[0].block_id
                    ch.end_block_id = ch_blks[-1].block_id
                    content_pages = [
                        b.source_page
                        for b in ch_blks
                        if b.source_page is not None and b.block_type not in ("header", "footer")
                    ] or [b.source_page for b in ch_blks if b.source_page is not None]
                    if content_pages:
                        ch.start_page = min(content_pages)
                        ch.end_page = max(content_pages)
                    ch.metadata["block_count"] = len(ch_blks)

            primary_source = chapter_infos[0].detection_source if chapter_infos else "unknown"
            primary_conf = chapter_infos[0].confidence if chapter_infos else 0.0
            ambiguity_notes: list[str] = []
            for ch in chapter_infos:
                for note in (ch.metadata or {}).get("ambiguity_notes", []):
                    if note not in ambiguity_notes:
                        ambiguity_notes.append(note)

            chapter_detection_meta: dict[str, Any] = {
                "source": primary_source,
                "confidence": primary_conf,
                "chapter_count": len(chapter_infos),
                "has_frontmatter": any(ch.chapter_id == "ch_000" for ch in chapter_infos),
                "ambiguity_notes": ambiguity_notes,
            }

            mean_ocr_conf = (
                round(sum(ocr_confidences) / len(ocr_confidences), 2) if ocr_confidences else None
            )
            min_ocr_conf = (
                round(ocr_min_conf_seen, 2)
                if ocr_min_conf_seen is not None
                else (round(min(ocr_confidences), 2) if ocr_confidences else None)
            )
            ocr_summary: dict[str, Any] = {
                "ocr_mode": ocr_mode,
                "ocr_engine": ocr_engine_used or ("tesseract" if ocr_pages_processed else None),
                "ocr_lang": ocr_lang,
                "ocr_dpi": ocr_dpi,
                "ocr_min_conf": ocr_min_conf,
                "ocr_dependent_pages": [p for p in report.ocr_dependent_pages if p in selected_pages],
                "ocr_pages_processed": ocr_pages_processed,
                "ocr_pages_unprocessed": ocr_pages_unprocessed,
                "ocr_blocks_count": ocr_blocks_count,
                "mean_ocr_confidence": mean_ocr_conf,
                "min_ocr_confidence": min_ocr_conf,
                "manual_review_block_ids": manual_review_block_ids,
            }

            metadata: dict[str, Any] = {
                "parser_version": PDF_PARSER_VERSION,
                "body_font_size": body_font_size,
                "extracted_pages": selected_pages,
                "total_source_pages": report.page_count,
                "ocr_dependent_pages": [p for p in report.ocr_dependent_pages if p in selected_pages],
                "ocr_summary": ocr_summary,
                "assets_dir": str(assets_dir),
                "has_toc": report.has_toc,
                "chapter_detection": chapter_detection_meta,
                "slide_detection": dict((report.metadata or {}).get("slide_detection") or {}),
                "warnings": report.warnings,
            }

            derived_title = _derive_extracted_title(
                raw_title=report.title,
                source_path=src,
                blocks=blocks,
                body_font_size=body_font_size,
            )

            return DocumentIR(
                doc_id=resolved_doc_id,
                source_path=str(src),
                source_sha256=report.source_sha256,
                source_format="pdf",
                pdf_classification=report.pdf_classification,
                title=derived_title,
                translated_title=None,
                page_count=len(selected_pages),
                metadata=metadata,
                chapters=chapter_infos,
                blocks=blocks,
            )
        finally:
            doc.close()
