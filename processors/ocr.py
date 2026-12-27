"""Lightweight ARM64-friendly OCR and page layout segmentation for scanned PDFs.

Uses PyMuPDF (single-page streaming render) + Pillow + NumPy + `tesseract --tsv`
subprocess (no OpenCV or heavy ML dependencies).

Design principles (STYLE.md §5, §7, §8):
- Memory-safe: renders ONE PDF page at a time, immediately releases the PyMuPDF
  pixmap, and unlinks temporary page PNG files in a `finally:` block.
- Diagrams & figures: detects non-text ink regions after masking OCR prose words,
  crops them cleanly at full DPI, and absorbs interior diagram labels while
  linking adjacent `Figure N:` captions.
- Scanned equations: NEVER guesses complex formulas from OCR text. Detects
  suspected display equations, expands the crop safely to include nearby
  equation symbols/bars without bleeding adjacent prose lines, saves a 300 DPI
  crop (`math_mode="image_fallback"`), and flags `manual_review_required=True`.
- Prose / headings / lists: reconstructs reading order with real Tesseract
  word-level confidences (`ocr_confidence`, `ocr_min_confidence`, `ocr_word_count`)
  and flags low-confidence or garbled blocks with `manual_review_required=True`.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import tempfile
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pymupdf
from PIL import Image

logger = logging.getLogger(__name__)

_CAPTION_RE = re.compile(
    r"^(?:Figure|Fig\.?|Table|Tab\.?|Chart|Diagram|Listing|Algorithm)\s*\d+",
    re.IGNORECASE,
)
_HEADING_PREFIX_RE = re.compile(
    r"^(?:Chapter|Part|Section|Appendix)\s+(?:\d+|[IVXLCDM]+|[A-Z])\b"
    r"|^\d+(?:\.\d+)*\.?\s+[A-Z]",
    re.IGNORECASE,
)
_ORDERED_LIST_RE = re.compile(
    r"^\s*(?:(\d{1,3})[.)]|\((\d{1,3})\)|([a-zA-Z])[.)]|\(([a-zA-Z])\))\s+(.+)$"
)
_UNORDERED_LIST_RE = re.compile(r"^\s*([•●▪■◦‣⁃\-–—\*])\s+(.+)$")
_EQ_NUMBER_RE = re.compile(r"(?:\(\s*\d+(?:\.\d+)*[a-z]?\s*\)|\[\s*\d+(?:\.\d+)*\s*\])\s*$")
_MATH_UNICODE_RE = re.compile(
    r"[\u2200-\u22FF\u2A00-\u2AFF\u0391-\u03A9\u03B1-\u03C9"
    r"\u2190-\u21FF\u00B1\u00D7\u00F7\u2070-\u209F\u00B2\u00B3\u00B9"
    r"\U0001D400-\U0001D7FF]"
)
_MATH_ASCII_OP_RE = re.compile(r"[=+\-*/^_<>|∫∑∏∂√±×÷≤≥≠≈∞]")
_ENGLISH_WORD_RE = re.compile(r"\b[A-Za-z]{4,}\b")
_MATH_FUNC_WORDS: frozenset[str] = frozenset(
    {
        "sin", "cos", "tan", "cot", "sec", "csc", "log", "exp", "lim",
        "max", "min", "arg", "sup", "inf", "det", "dim", "mod", "grad",
        "sqrt", "frac", "sum", "int", "prod", "sinh", "cosh", "tanh",
    }
)


def is_tesseract_available() -> dict[str, Any]:
    """Check whether the `tesseract` binary is installed and list available languages."""
    binary = shutil.which("tesseract")
    if not binary:
        return {
            "available": False,
            "binary": None,
            "version": None,
            "languages": [],
        }

    version: Optional[str] = None
    languages: list[str] = []

    try:
        v_proc = subprocess.run(
            [binary, "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        first_line = (v_proc.stdout or v_proc.stderr or "").strip().splitlines()
        if first_line:
            version = first_line[0].strip()
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("Failed to query tesseract --version: %s", exc)
        return {
            "available": False,
            "binary": binary,
            "version": None,
            "languages": [],
        }

    try:
        l_proc = subprocess.run(
            [binary, "--list-langs"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        raw_out = (l_proc.stdout or "") + "\n" + (l_proc.stderr or "")
        for ln in raw_out.splitlines():
            s = ln.strip()
            if not s or s.lower().startswith("list of available") or "/" in s or " " in s:
                continue
            if s not in languages:
                languages.append(s)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("Failed to query tesseract --list-langs: %s", exc)

    return {
        "available": True,
        "binary": binary,
        "version": version,
        "languages": sorted(languages),
    }


@dataclass
class _OcrWord:
    block_num: int
    par_num: int
    line_num: int
    word_num: int
    x0: int
    y0: int
    x1: int
    y1: int
    conf: float
    text: str


@dataclass
class _OcrLine:
    block_num: int
    par_num: int
    line_num: int
    words: list[_OcrWord]
    x0: int
    y0: int
    x1: int
    y1: int
    text: str
    mean_conf: float
    min_conf: float
    median_word_h: float


@dataclass
class _OcrParagraph:
    lines: list[_OcrLine]
    x0: int
    y0: int
    x1: int
    y1: int
    words: list[_OcrWord] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(ln.text for ln in self.lines)

    @property
    def word_count(self) -> int:
        return len(self.words)

    @property
    def mean_conf(self) -> float:
        if not self.words:
            return 0.0
        return round(sum(w.conf for w in self.words) / len(self.words), 2)

    @property
    def min_conf(self) -> float:
        if not self.words:
            return 0.0
        return round(min(w.conf for w in self.words), 2)

    @property
    def median_line_height(self) -> float:
        hs = sorted(ln.median_word_h for ln in self.lines if ln.median_word_h > 0)
        if not hs:
            return float(self.y1 - self.y0)
        return float(hs[len(hs) // 2])


def _run_tesseract_tsv(
    png_path: Path,
    *,
    lang: str = "eng",
    dpi: int = 300,
    psm: int = 3,
    timeout: int = 90,
) -> list[_OcrWord]:
    """Run `tesseract <png> stdout -l <lang> --psm <psm> --dpi <dpi> tsv` and parse word boxes."""
    binary = shutil.which("tesseract")
    if not binary:
        raise RuntimeError("tesseract binary not found on PATH")

    cmd = [
        binary,
        str(png_path),
        "stdout",
        "-l",
        lang,
        "--psm",
        str(psm),
        "--dpi",
        str(dpi),
        "tsv",
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"tesseract exited with code {proc.returncode}: {(proc.stderr or '').strip()[:400]}"
        )

    words: list[_OcrWord] = []
    lines = (proc.stdout or "").splitlines()
    if not lines:
        return words

    header = lines[0].split("\t")
    col_idx = {name.strip(): idx for idx, name in enumerate(header)}
    required = {"level", "block_num", "par_num", "line_num", "word_num", "left", "top", "width", "height", "conf", "text"}
    if not required.issubset(col_idx):
        return words

    for raw_line in lines[1:]:
        if not raw_line:
            continue
        cols = raw_line.split("\t")
        if len(cols) < len(header):
            continue
        try:
            level = int(cols[col_idx["level"]])
            if level != 5:
                continue
            text = cols[col_idx["text"]].strip()
            if not text:
                continue
            conf = float(cols[col_idx["conf"]])
            if conf < 0:
                continue
            left = int(cols[col_idx["left"]])
            top = int(cols[col_idx["top"]])
            width = int(cols[col_idx["width"]])
            height = int(cols[col_idx["height"]])
            if width <= 0 or height <= 0:
                continue
            words.append(
                _OcrWord(
                    block_num=int(cols[col_idx["block_num"]]),
                    par_num=int(cols[col_idx["par_num"]]),
                    line_num=int(cols[col_idx["line_num"]]),
                    word_num=int(cols[col_idx["word_num"]]),
                    x0=left,
                    y0=top,
                    x1=left + width,
                    y1=top + height,
                    conf=conf,
                    text=text,
                )
            )
        except (ValueError, IndexError):
            continue

    return words


def _build_lines(words: list[_OcrWord]) -> list[_OcrLine]:
    """Group Tesseract words into structured lines."""
    grouped: dict[tuple[int, int, int], list[_OcrWord]] = {}
    for w in words:
        grouped.setdefault((w.block_num, w.par_num, w.line_num), []).append(w)

    ocr_lines: list[_OcrLine] = []
    for (bnum, pnum, lnum), wlist in grouped.items():
        wlist.sort(key=lambda w: (w.x0, w.word_num))
        x0 = min(w.x0 for w in wlist)
        y0 = min(w.y0 for w in wlist)
        x1 = max(w.x1 for w in wlist)
        y1 = max(w.y1 for w in wlist)
        text = " ".join(w.text for w in wlist).strip()
        if not text:
            continue
        confs = [w.conf for w in wlist]
        # Use full line bbox height (much more stable than per-word height across ascenders/descenders)
        line_h = float(y1 - y0)
        ocr_lines.append(
            _OcrLine(
                block_num=bnum,
                par_num=pnum,
                line_num=lnum,
                words=wlist,
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                text=text,
                mean_conf=round(sum(confs) / len(confs), 2),
                min_conf=round(min(confs), 2),
                median_word_h=line_h,
            )
        )

    ocr_lines.sort(key=lambda ln: (ln.y0, ln.x0))
    return ocr_lines


def _dilate_binary(mask: np.ndarray, radius: int) -> np.ndarray:
    """Fast pure-NumPy 2D box dilation (separable horizontal + vertical OR)."""
    if radius <= 0:
        return mask
    h, w = mask.shape
    # Horizontal pass
    horiz = mask.copy()
    for d in range(1, radius + 1):
        horiz[:, d:] |= mask[:, :-d]
        horiz[:, :-d] |= mask[:, d:]
    # Vertical pass
    out = horiz.copy()
    for d in range(1, radius + 1):
        out[d:, :] |= horiz[:-d, :]
        out[:-d, :] |= horiz[d:, :]
    return out


def _find_connected_bboxes(binary_mask: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """Find connected component bounding boxes `(x0, y0, x1, y1, pixel_count)` on a small binary mask."""
    h, w = binary_mask.shape
    visited = np.zeros((h, w), dtype=np.bool_)
    ys, xs = np.nonzero(binary_mask)
    if len(ys) == 0:
        return []

    bboxes: list[tuple[int, int, int, int, int]] = []
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        visited[sy, sx] = True
        q: deque[tuple[int, int]] = deque([(sy, sx)])
        min_x = max_x = sx
        min_y = max_y = sy
        count = 0

        while q:
            cy, cx = q.popleft()
            count += 1
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy

            # 8-connectivity neighbors
            y_lo = cy - 1 if cy > 0 else 0
            y_hi = cy + 1 if cy + 1 < h else h - 1
            x_lo = cx - 1 if cx > 0 else 0
            x_hi = cx + 1 if cx + 1 < w else w - 1
            for ny in range(y_lo, y_hi + 1):
                for nx in range(x_lo, x_hi + 1):
                    if binary_mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        q.append((ny, nx))

        bboxes.append((min_x, min_y, max_x + 1, max_y + 1, count))
    return bboxes


def _bbox_overlap_ratio(inner: tuple[int, int, int, int], outer: tuple[int, int, int, int]) -> float:
    ix0 = max(inner[0], outer[0])
    iy0 = max(inner[1], outer[1])
    ix1 = min(inner[2], outer[2])
    iy1 = min(inner[3], outer[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area = max(1, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area


def _detect_figures_from_ink(
    gray_full: np.ndarray,
    ocr_lines: list[_OcrLine],
    dpi: int,
) -> list[tuple[int, int, int, int]]:
    """Detect non-text diagram/figure bounding boxes in full-res pixel coordinates.

    Masks out confirmed OCR text boxes on a downsampled grayscale ink map, dilates
    remaining graphic strokes/shapes into unified diagram regions, and filters out
    thin borders, divider lines, and tiny noise.
    """
    full_h, full_w = gray_full.shape
    scale = 8  # e.g. 2550x3300 -> ~319x412 (fast & low memory)
    ds_w = max(1, full_w // scale)
    ds_h = max(1, full_h // scale)

    # Downsample by 25th percentile (block-wise): preserves 2px+ diagram lines/fills while ignoring 1px scan speckle
    trim_h = ds_h * scale
    trim_w = ds_w * scale
    blocks_8x8 = gray_full[:trim_h, :trim_w].reshape(ds_h, scale, ds_w, scale).transpose(0, 2, 1, 3).reshape(ds_h, ds_w, scale * scale)
    ds_gray = np.partition(blocks_8x8, 12, axis=2)[:, :, 12]  # ~19th percentile of 64 pixels

    # Adaptive ink threshold (robust to light gray scanned paper)
    bg_level = int(np.percentile(ds_gray, 95))
    ink_thresh = max(140, min(220, bg_level - 28))
    ink = ds_gray < ink_thresh

    # Mask out OCR word boxes (keep a small margin) so prose paragraphs vanish from the ink map
    masked = ink.copy()
    pad_px = max(2, int(round(0.02 * dpi)))  # ~6 px at 300 DPI
    for ln in ocr_lines:
        for w in ln.words:
            # Do NOT mask single-pixel noise or gigantic false word boxes covering a whole diagram
            ww_pt = (w.x1 - w.x0) * 72.0 / dpi
            wh_pt = (w.y1 - w.y0) * 72.0 / dpi
            if wh_pt > 60.0 and ww_pt > 60.0:
                continue
            x0 = max(0, (w.x0 - pad_px) // scale)
            y0 = max(0, (w.y0 - pad_px) // scale)
            x1 = min(ds_w, (w.x1 + pad_px + scale - 1) // scale)
            y1 = min(ds_h, (w.y1 + pad_px + scale - 1) // scale)
            masked[y0:y1, x0:x1] = False

    # Dilate slightly to bridge arrows, axes, labels, and boxes belonging to one diagram
    dil_r = max(2, int(round((10.0 * dpi / 72.0) / scale)))  # ~10pt dilation
    dilated = _dilate_binary(masked, radius=dil_r)

    raw_comps = _find_connected_bboxes(dilated)
    page_area_px = float(full_w * full_h)
    min_w_px = int(65.0 * dpi / 72.0)  # >= 65 pt wide
    min_h_px = int(50.0 * dpi / 72.0)  # >= 50 pt tall

    candidates: list[tuple[int, int, int, int]] = []
    for cx0, cy0, cx1, cy1, _ in raw_comps:
        # Convert back to full-res pixel coords, tightening to actual un-dilated ink inside
        sub_ink = masked[cy0:cy1, cx0:cx1]
        ys, xs = np.nonzero(sub_ink)
        if len(ys) == 0:
            continue
        tx0 = max(0, (cx0 + int(xs.min())) * scale)
        ty0 = max(0, (cy0 + int(ys.min())) * scale)
        tx1 = min(full_w, (cx0 + int(xs.max()) + 1) * scale)
        ty1 = min(full_h, (cy0 + int(ys.max()) + 1) * scale)

        bw = tx1 - tx0
        bh = ty1 - ty0
        if bw < min_w_px or bh < min_h_px:
            continue
        if (bw * bh) / page_area_px < 0.008:
            continue
        # Reject extreme aspect ratios (horizontal rules / page borders)
        aspect = max(bw / max(1, bh), bh / max(1, bw))
        if aspect > 12.0:
            continue
        # Reject full-page scanner border artifact
        if bw > 0.93 * full_w and bh > 0.93 * full_h:
            continue

        # Verify real ink density in original grayscale crop
        crop_gray = gray_full[ty0:ty1, tx0:tx1]
        ink_ratio = float(np.mean(crop_gray < ink_thresh))
        if ink_ratio < 0.012 or ink_ratio > 0.92:
            continue

        # Distinguish genuine diagram/figure from noisy/shaded prose box:
        # Reject candidates that substantially overlap a long (>= 7 word) OCR prose line
        has_long_prose = any(
            len(ln.words) >= 7
            and _bbox_overlap_ratio((ln.x0, ln.y0, ln.x1, ln.y1), (tx0, ty0, tx1, ty1)) >= 0.5
            for ln in ocr_lines
        )
        if has_long_prose:
            continue

        non_text_ratio = float(np.mean(masked[cy0:cy1, cx0:cx1]))
        if non_text_ratio < 0.025:
            continue

        candidates.append((tx0, ty0, tx1, ty1))

    # Merge overlapping, closely adjacent, or horizontally aligned same-band figure boxes
    def _merge_boxes(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
        ordered = sorted(boxes, key=lambda b: (b[1], b[0]))
        out: list[tuple[int, int, int, int]] = []
        v_gap = int(14.0 * dpi / 72.0)
        h_gap_same_band = int(42.0 * dpi / 72.0)
        for box in ordered:
            merged_flag = False
            for idx, prev in enumerate(out):
                y_overlap = min(prev[3], box[3]) - max(prev[1], box[1])
                min_h = max(1, min(prev[3] - prev[1], box[3] - box[1]))
                same_band = (y_overlap / min_h) >= 0.45
                h_gap = h_gap_same_band if same_band else v_gap
                if (
                    box[0] <= prev[2] + h_gap
                    and box[2] >= prev[0] - h_gap
                    and box[1] <= prev[3] + v_gap
                    and box[3] >= prev[1] - v_gap
                ):
                    out[idx] = (
                        min(prev[0], box[0]),
                        min(prev[1], box[1]),
                        max(prev[2], box[2]),
                        max(prev[3], box[3]),
                    )
                    merged_flag = True
                    break
            if not merged_flag:
                out.append(box)
        return out

    merged = _merge_boxes(candidates)
    # Run a second pass in case transitivity joined 3+ sub-components (e.g. 3 diagram boxes)
    merged = _merge_boxes(merged)

    # Expand each figure box slightly to include short interior text labels (never captions/prose!)
    expanded_boxes: list[tuple[int, int, int, int]] = []
    margin = int(8.0 * dpi / 72.0)
    for fx0, fy0, fx1, fy1 in merged:
        ex0, ey0, ex1, ey1 = fx0, fy0, fx1, fy1
        for ln in ocr_lines:
            if _CAPTION_RE.match(ln.text):
                continue
            if len(ln.words) <= 6 and _bbox_overlap_ratio((ln.x0, ln.y0, ln.x1, ln.y1), (fx0 - margin, fy0 - margin, fx1 + margin, fy1 + margin)) >= 0.45:
                ex0 = min(ex0, ln.x0)
                ey0 = min(ey0, ln.y0)
                ex1 = max(ex1, ln.x1)
                ey1 = max(ey1, ln.y1)
        pad = int(6.0 * dpi / 72.0)
        expanded_boxes.append(
            (
                max(0, ex0 - pad),
                max(0, ey0 - pad),
                min(full_w, ex1 + pad),
                min(full_h, ey1 + pad),
            )
        )
    return _merge_boxes(expanded_boxes)


def _dilate_binary_xy(mask: np.ndarray, rx: int, ry: int) -> np.ndarray:
    """Fast pure-NumPy 2D box dilation with independent horizontal (rx) and vertical (ry) radii."""
    out = mask
    if rx > 0:
        horiz = out.copy()
        for d in range(1, rx + 1):
            horiz[:, d:] |= out[:, :-d]
            horiz[:, :-d] |= out[:, d:]
        out = horiz
    if ry > 0:
        vert = out.copy()
        for d in range(1, ry + 1):
            vert[d:, :] |= out[:-d, :]
            vert[:-d, :] |= out[d:, :]
        out = vert
    return out


def _detect_unmasked_equations_from_ink(
    gray_full: np.ndarray,
    ocr_lines: list[_OcrLine],
    figure_bboxes: list[tuple[int, int, int, int]],
    existing_eq_bboxes: list[tuple[int, int, int, int]],
    dpi: int,
) -> list[tuple[int, int, int, int]]:
    """Detect tall/2D display equations that Tesseract skipped completely (0 OCR words)
    and that fell below the large-figure threshold.

    Looks for unmasked horizontally-centered/indented ink regions (e.g. integrals,
    fractions, matrices) separated from prose so equations are NEVER silently dropped.
    """
    full_h, full_w = gray_full.shape
    scale = 4  # Fine enough to keep thin 1-2px integral/fraction strokes visible
    ds_w = max(1, full_w // scale)
    ds_h = max(1, full_h // scale)
    trim_h = ds_h * scale
    trim_w = ds_w * scale

    ds_min = gray_full[:trim_h, :trim_w].reshape(ds_h, scale, ds_w, scale).min(axis=(1, 3))
    bg_level = int(np.percentile(ds_min, 95))
    ink_thresh = max(130, min(215, bg_level - 35))
    ink = ds_min < ink_thresh

    # Mask out all OCR words, detected figures, and already-detected OCR equations
    masked = ink.copy()
    word_pad = max(3, int(round(4.0 * dpi / 72.0)))
    for ln in ocr_lines:
        for w in ln.words:
            x0 = max(0, (w.x0 - word_pad) // scale)
            y0 = max(0, (w.y0 - word_pad) // scale)
            x1 = min(ds_w, (w.x1 + word_pad + scale - 1) // scale)
            y1 = min(ds_h, (w.y1 + word_pad + scale - 1) // scale)
            masked[y0:y1, x0:x1] = False

    box_pad = int(round(6.0 * dpi / 72.0))
    for bx0, by0, bx1, by1 in list(figure_bboxes) + list(existing_eq_bboxes):
        x0 = max(0, (bx0 - box_pad) // scale)
        y0 = max(0, (by0 - box_pad) // scale)
        x1 = min(ds_w, (bx1 + box_pad + scale - 1) // scale)
        y1 = min(ds_h, (by1 + box_pad + scale - 1) // scale)
        masked[y0:y1, x0:x1] = False

    # Fuse horizontally spaced symbols of one display equation (e.g. ∫_0^∞ ... = √π/2)
    rx = max(3, int(round((18.0 * dpi / 72.0) / scale)))
    ry = max(2, int(round((6.0 * dpi / 72.0) / scale)))
    dilated = _dilate_binary_xy(masked, rx=rx, ry=ry)
    comps = _find_connected_bboxes(dilated)

    min_w_px = int(28.0 * dpi / 72.0)
    max_w_px = int(0.85 * full_w)
    min_h_px = int(16.0 * dpi / 72.0)
    max_h_px = int(115.0 * dpi / 72.0)
    page_center_x = full_w * 0.5

    results: list[tuple[int, int, int, int]] = []
    for cx0, cy0, cx1, cy1, _ in comps:
        sub_ink = masked[cy0:cy1, cx0:cx1]
        ys, xs = np.nonzero(sub_ink)
        if len(ys) == 0:
            continue
        tx0 = max(0, (cx0 + int(xs.min())) * scale)
        ty0 = max(0, (cy0 + int(ys.min())) * scale)
        tx1 = min(full_w, (cx0 + int(xs.max()) + 1) * scale)
        ty1 = min(full_h, (cy0 + int(ys.max()) + 1) * scale)

        bw = tx1 - tx0
        bh = ty1 - ty0
        if bw < min_w_px or bw > max_w_px or bh < min_h_px or bh > max_h_px:
            continue
        # Reject thin full-width divider lines / rules
        if (bw / max(1, bh)) > 16.0:
            continue

        # Must be horizontally centered or indented (typical display equation placement)
        comp_center_x = (tx0 + tx1) * 0.5
        centered = abs(comp_center_x - page_center_x) <= (0.16 * full_w)
        indented = (tx0 >= 0.14 * full_w) and ((full_w - tx1) >= 0.14 * full_w)
        if not (centered or indented):
            continue

        # Must not overlap a multi-word OCR prose line (either direction of overlap)
        overlaps_prose = any(
            len(ln.words) >= 4
            and (
                _bbox_overlap_ratio((tx0, ty0, tx1, ty1), (ln.x0, ln.y0, ln.x1, ln.y1)) > 0.15
                or _bbox_overlap_ratio((ln.x0, ln.y0, ln.x1, ln.y1), (tx0, ty0, tx1, ty1)) >= 0.45
            )
            for ln in ocr_lines
        )
        if overlaps_prose:
            continue

        # Verify dark crisp equation ink (avoid faint noise/watermarks)
        crop_gray = gray_full[ty0:ty1, tx0:tx1]
        if int(crop_gray.min()) > 150:
            continue
        ink_ratio = float(np.mean(crop_gray < ink_thresh))
        if ink_ratio < 0.015 or ink_ratio > 0.70:
            continue

        results.append((tx0, ty0, tx1, ty1))

    results.sort(key=lambda b: (b[1], b[0]))
    return results


def _recover_faded_text_lines(
    gray_full: np.ndarray,
    ocr_lines: list[_OcrLine],
    occupied_boxes: list[tuple[int, int, int, int]],
    *,
    dpi: int,
    lang: str,
) -> list[_OcrLine]:
    """Detect low-contrast/faded horizontal text bands missed by full-page Otsu OCR
    and run local Tesseract `--psm 6` on those bands so faded paragraphs are recovered
    with honest OCR confidence rather than silently dropped."""
    full_h, full_w = gray_full.shape
    scale = 8
    ds_w = max(1, full_w // scale)
    ds_h = max(1, full_h // scale)
    trim_h = ds_h * scale
    trim_w = ds_w * scale

    ds_min = gray_full[:trim_h, :trim_w].reshape(ds_h, scale, ds_w, scale).min(axis=(1, 3))
    bg_level = int(np.percentile(ds_min, 95))
    # Catch faded gray ink (e.g. luminance 100..235 on 255 background)
    faint_thresh = max(140, bg_level - 14)
    faint_ink = ds_min < faint_thresh

    masked = faint_ink.copy()
    pad = int(round(8.0 * dpi / 72.0))
    for ln in ocr_lines:
        x0 = max(0, (ln.x0 - pad) // scale)
        y0 = max(0, (ln.y0 - pad) // scale)
        x1 = min(ds_w, (ln.x1 + pad + scale - 1) // scale)
        y1 = min(ds_h, (ln.y1 + pad + scale - 1) // scale)
        masked[y0:y1, x0:x1] = False
    for bx0, by0, bx1, by1 in occupied_boxes:
        x0 = max(0, (bx0 - pad) // scale)
        y0 = max(0, (by0 - pad) // scale)
        x1 = min(ds_w, (bx1 + pad + scale - 1) // scale)
        y1 = min(ds_h, (by1 + pad + scale - 1) // scale)
        masked[y0:y1, x0:x1] = False

    rx = max(3, int(round((20.0 * dpi / 72.0) / scale)))
    ry = max(2, int(round((10.0 * dpi / 72.0) / scale)))
    dilated = _dilate_binary_xy(masked, rx=rx, ry=ry)
    comps = _find_connected_bboxes(dilated)

    min_w_px = int(110.0 * dpi / 72.0)
    min_h_px = int(16.0 * dpi / 72.0)
    max_h_px = int(240.0 * dpi / 72.0)

    recovered: list[_OcrLine] = []
    block_id_base = 9000

    for idx, (cx0, cy0, cx1, cy1, _) in enumerate(comps):
        # Tighten to actual unmasked faint ink before adding small crop pad
        sub_mask = masked[cy0:cy1, cx0:cx1]
        ys, xs = np.nonzero(sub_mask)
        if len(ys) == 0:
            continue
        tx0 = max(0, (cx0 + int(xs.min())) * scale - pad)
        ty0 = max(0, (cy0 + int(ys.min())) * scale - pad)
        tx1 = min(full_w, (cx0 + int(xs.max()) + 1) * scale + pad)
        ty1 = min(full_h, (cy0 + int(ys.max()) + 1) * scale + pad)
        bw = tx1 - tx0
        bh = ty1 - ty0
        if bw < min_w_px or bh < min_h_px or bh > max_h_px:
            continue

        # Never re-OCR regions that already overlap detected figures, equations, or OCR lines!
        if any(
            _bbox_overlap_ratio((tx0, ty0, tx1, ty1), ob) >= 0.12
            or _bbox_overlap_ratio(ob, (tx0, ty0, tx1, ty1)) >= 0.25
            for ob in occupied_boxes
        ):
            continue
        if any(
            _bbox_overlap_ratio((ln.x0, ln.y0, ln.x1, ln.y1), (tx0, ty0, tx1, ty1)) >= 0.25
            for ln in ocr_lines
        ):
            continue

        crop = gray_full[ty0:ty1, tx0:tx1]
        c_p2 = float(np.percentile(crop, 2))
        c_p95 = float(np.percentile(crop, 95))
        # Only re-OCR genuinely low-contrast / faded regions (p2 >= 60 excludes sharp black text/images)
        if c_p95 - c_p2 < 12.0 or c_p2 < 60.0:
            continue

        # Stretch from true crop min to p95 so faded ink becomes dark while light gray background stays bright
        c_lo = float(crop.min())
        stretched = np.clip(
            (crop.astype(np.float32) - c_lo) * (240.0 / max(1.0, c_p95 - c_lo)) + 15.0,
            0,
            255,
        ).astype(np.uint8)
        tmp_band: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(prefix="ocr_faded_", suffix=".png", delete=False) as tf:
                tmp_band = Path(tf.name)
            Image.fromarray(stretched, mode="L").convert("RGB").save(tmp_band, format="PNG")
            band_words = _run_tesseract_tsv(tmp_band, lang=lang, dpi=dpi, psm=6, timeout=45)
        except Exception as exc:
            logger.debug("Local faded-band OCR failed: %s", exc)
            continue
        finally:
            if tmp_band is not None and tmp_band.exists():
                try:
                    os.unlink(tmp_band)
                except OSError:
                    pass

        if len(band_words) < 4:
            continue

        # Reject pure scanner-noise gibberish (require real alphabetic words & reasonable raw conf)
        raw_text = " ".join(w.text for w in band_words)
        alpha_words = re.findall(r"\b[A-Za-z]{3,}\b", raw_text)
        raw_mean_conf = sum(w.conf for w in band_words) / len(band_words)
        if len(alpha_words) < 3 or raw_mean_conf < 35.0:
            continue

        # Offset word coordinates back to full page and apply honest contrast-degradation confidence factor
        # because full-page OCR could not read this degraded low-contrast band without local enhancement
        contrast_factor = min(0.68, max(0.35, (c_p95 - c_p2) / 180.0))
        shifted_words: list[_OcrWord] = []
        for w in band_words:
            shifted_words.append(
                _OcrWord(
                    block_num=block_id_base + idx,
                    par_num=w.par_num,
                    line_num=w.line_num,
                    word_num=w.word_num,
                    x0=tx0 + w.x0,
                    y0=ty0 + w.y0,
                    x1=tx0 + w.x1,
                    y1=ty0 + w.y1,
                    conf=round(w.conf * contrast_factor, 2),
                    text=w.text,
                )
            )
        for cand_ln in _build_lines(shifted_words):
            if any(
                _bbox_overlap_ratio((cand_ln.x0, cand_ln.y0, cand_ln.x1, cand_ln.y1), (ln.x0, ln.y0, ln.x1, ln.y1)) >= 0.15
                for ln in ocr_lines
            ):
                continue
            if any(
                _bbox_overlap_ratio((cand_ln.x0, cand_ln.y0, cand_ln.x1, cand_ln.y1), ob) >= 0.15
                for ob in occupied_boxes
            ):
                continue
            recovered.append(cand_ln)

    return recovered


def _is_suspected_equation_line(
    line: _OcrLine,
    *,
    body_left_px: float,
    body_right_px: float,
    page_w: int,
) -> bool:
    """Heuristic detecting display mathematical equation lines on a scanned page.

    Carefully distinguishes centered/math-dense display equations from normal
    prose, headings, captions, lists, and blurred low-contrast prose paragraphs.
    """
    txt = line.text.strip()
    if not txt:
        return False
    if _CAPTION_RE.match(txt) or _HEADING_PREFIX_RE.match(txt):
        return False
    if _ORDERED_LIST_RE.match(txt) or _UNORDERED_LIST_RE.match(txt):
        return False

    # Count regular 4+ letter English prose words (excluding known math function names)
    eng_words = [
        w for w in _ENGLISH_WORD_RE.findall(txt) if w.lower() not in _MATH_FUNC_WORDS
    ]
    all_tokens = txt.split()
    n_toks = max(1, len(all_tokens))
    eng_ratio = len(eng_words) / n_toks

    # Normal multi-word English prose sentences (even blurred!) have >= 4 English words and high eng_ratio
    if len(eng_words) >= 4 and eng_ratio >= 0.45:
        return False
    # Left-aligned wide line (> 62% of body width) with >= 3 English words is prose, not display math
    body_w = max(1.0, body_right_px - body_left_px)
    line_w = float(line.x1 - line.x0)
    is_left_aligned = (line.x0 - body_left_px) < (0.08 * body_w)
    if is_left_aligned and (line_w / body_w) > 0.62 and len(eng_words) >= 3:
        return False

    # Horizontal centering signal (common for display equations!)
    left_indent = line.x0 - body_left_px
    right_indent = body_right_px - line.x1
    is_indented_or_centered = left_indent > (0.10 * body_w) and (
        right_indent > (0.08 * body_w) or bool(_EQ_NUMBER_RE.search(txt))
    )

    has_unicode_math = bool(_MATH_UNICODE_RE.search(txt))
    has_equals = "=" in txt
    has_eq_num = bool(_EQ_NUMBER_RE.search(txt))
    math_ops = len(_MATH_ASCII_OP_RE.findall(txt))
    non_space_chars = max(1, len(re.sub(r"\s+", "", txt)))
    op_density = math_ops / non_space_chars

    # Strong math triggers:
    # 1. Contains explicit '=' with low English prose word count
    if has_equals and len(eng_words) <= 2:
        return True
    # 2. Contains Unicode math/Greek symbols with low English prose word count
    if has_unicode_math and len(eng_words) <= 2 and (is_indented_or_centered or op_density >= 0.08 or len(all_tokens) <= 8):
        return True
    # 3. Centered/indented short line with math operators/symbols or equation number `(1)`
    if is_indented_or_centered and len(eng_words) <= 1 and (has_eq_num or math_ops >= 2 or (line.mean_conf < 72.0 and non_space_chars <= 32)):
        return True
    # 4. Very high math operator density on a short line
    if op_density >= 0.22 and len(eng_words) <= 1 and non_space_chars >= 3:
        return True

    return False


def _is_suspected_equation_paragraph(
    para: _OcrParagraph,
    *,
    body_left_px: float,
    body_right_px: float,
    page_w: int,
) -> bool:
    """Check whether an OCR paragraph block is a display equation."""
    if not para.lines:
        return False
    # Never classify a long multi-line paragraph (>= 5 lines) as an equation unless every line is math
    eq_line_flags = [
        _is_suspected_equation_line(
            ln, body_left_px=body_left_px, body_right_px=body_right_px, page_w=page_w
        )
        for ln in para.lines
    ]
    if len(para.lines) <= 3 and any(eq_line_flags):
        # Verify the combined paragraph isn't mostly English prose
        combined = " ".join(ln.text for ln in para.lines)
        eng_words = [
            w for w in _ENGLISH_WORD_RE.findall(combined) if w.lower() not in _MATH_FUNC_WORDS
        ]
        if len(eng_words) <= 2:
            return True
    if len(para.lines) >= 2 and all(eq_line_flags):
        return True
    return False


def _group_lines_into_paragraphs(
    lines: list[_OcrLine],
    *,
    median_lh: float,
    body_left_px: float,
    body_right_px: float,
    page_w: int,
) -> list[_OcrParagraph]:
    """Group OCR lines into semantic paragraphs, splitting headings, lists, and equations cleanly."""
    if not lines:
        return []

    sorted_lines = sorted(lines, key=lambda ln: (ln.y0, ln.x0))
    paragraphs: list[_OcrParagraph] = []
    cur_lines: list[_OcrLine] = []

    def flush() -> None:
        nonlocal cur_lines
        if not cur_lines:
            return
        words = [w for ln in cur_lines for w in ln.words]
        paragraphs.append(
            _OcrParagraph(
                lines=list(cur_lines),
                x0=min(ln.x0 for ln in cur_lines),
                y0=min(ln.y0 for ln in cur_lines),
                x1=max(ln.x1 for ln in cur_lines),
                y1=max(ln.y1 for ln in cur_lines),
                words=words,
            )
        )
        cur_lines = []

    for ln in sorted_lines:
        if not cur_lines:
            cur_lines.append(ln)
            continue

        prev = cur_lines[-1]
        vgap = ln.y0 - prev.y1
        same_tess_par = (ln.block_num == prev.block_num and ln.par_num == prev.par_num)
        large_gap = vgap > max(10.0, 0.95 * median_lh)
        height_jump = (
            abs(ln.median_word_h - prev.median_word_h) > (0.28 * max(1.0, median_lh))
            and (ln.median_word_h >= 1.28 * median_lh or prev.median_word_h >= 1.28 * median_lh)
        )
        prev_is_eq = _is_suspected_equation_line(
            prev, body_left_px=body_left_px, body_right_px=body_right_px, page_w=page_w
        )
        curr_is_eq = _is_suspected_equation_line(
            ln, body_left_px=body_left_px, body_right_px=body_right_px, page_w=page_w
        )
        eq_boundary = prev_is_eq != curr_is_eq
        # Split BEFORE a new caption starts (never split wrapped continuation lines of the same caption!)
        starts_caption = bool(_CAPTION_RE.match(ln.text))
        starts_list = bool(_ORDERED_LIST_RE.match(ln.text) or _UNORDERED_LIST_RE.match(ln.text))
        prev_is_list = bool(_ORDERED_LIST_RE.match(prev.text) or _UNORDERED_LIST_RE.match(prev.text))
        list_boundary = (starts_list and not prev_is_list) or (prev_is_list and not starts_list and large_gap)

        # Keep closely stacked multi-line equations together (e.g. numerator + fraction bar + denominator)
        if prev_is_eq and curr_is_eq and vgap <= 1.8 * median_lh:
            cur_lines.append(ln)
            continue

        if (not same_tess_par and vgap > 0.65 * median_lh) or large_gap or height_jump or eq_boundary or starts_caption or list_boundary:
            flush()
        cur_lines.append(ln)

    flush()
    return paragraphs


def _refine_equation_crop_bbox(
    eq_bbox: tuple[int, int, int, int],
    gray_full: np.ndarray,
    other_bboxes: list[tuple[int, int, int, int]],
    dpi: int,
) -> tuple[int, int, int, int]:
    """Expand an OCR equation bbox to capture full un-OCRed symbols (integrals, bars, brackets)
    while clamping top/bottom cleanly before adjacent prose lines to prevent ascender bleed."""
    full_h, full_w = gray_full.shape
    x0, y0, x1, y1 = eq_bbox

    # Find nearest non-equation block directly above and below
    nearest_above = 0
    nearest_below = full_h
    for ox0, oy0, ox1, oy1 in other_bboxes:
        if oy1 <= y0 + int(4 * dpi / 72.0) and oy1 > nearest_above:
            nearest_above = oy1
        if oy0 >= y1 - int(4 * dpi / 72.0) and oy0 < nearest_below:
            nearest_below = oy0

    # Safe vertical band: allow expansion for tall integrals/summation limits without touching prose
    max_v_expand = int(28.0 * dpi / 72.0)
    safe_top = max(nearest_above + int(3.0 * dpi / 72.0), y0 - max_v_expand) if nearest_above > 0 else max(0, y0 - max_v_expand)
    safe_bot = min(nearest_below - int(3.0 * dpi / 72.0), y1 + max_v_expand) if nearest_below < full_h else min(full_h, y1 + max_v_expand)
    if safe_top > y0:
        safe_top = max(0, (nearest_above + y0) // 2)
    if safe_bot < y1:
        safe_bot = min(full_h, (nearest_below + y1) // 2)

    # Search horizontally within the equation's vertical band for nearby math ink (e.g. missed ∫ sign or equation number)
    h_expand = int(75.0 * dpi / 72.0)
    band_x0 = max(0, x0 - h_expand)
    band_x1 = min(full_w, x1 + h_expand)

    bg_level = int(np.percentile(gray_full, 95))
    ink_thresh = max(150, min(230, bg_level - 22))
    band = gray_full[safe_top:safe_bot, band_x0:band_x1] < ink_thresh

    ys, xs = np.nonzero(band)
    if len(ys) > 0:
        rx0 = band_x0 + int(xs.min())
        ry0 = safe_top + int(ys.min())
        rx1 = band_x0 + int(xs.max()) + 1
        ry1 = safe_top + int(ys.max()) + 1
    else:
        rx0, ry0, rx1, ry1 = x0, y0, x1, y1

    # Add tight clean margin while staying strictly inside safe_top..safe_bot
    pad_x = int(8.0 * dpi / 72.0)
    pad_y = int(6.0 * dpi / 72.0)
    fx0 = max(0, rx0 - pad_x)
    fy0 = max(safe_top, ry0 - pad_y)
    fx1 = min(full_w, rx1 + pad_x)
    fy1 = min(safe_bot, ry1 + pad_y)
    return (fx0, fy0, fx1, fy1)


def _dehyphenate_prose(lines: list[_OcrLine]) -> str:
    """Join wrapped OCR prose lines, repairing obvious soft end-of-line hyphens."""
    out = ""
    for ln in lines:
        part = ln.text.strip()
        if not part:
            continue
        if not out:
            out = part
        elif (
            out.endswith("-")
            and len(out) >= 2
            and out[-2].islower()
            and part[0].islower()
        ):
            out = out[:-1] + part
        else:
            out = f"{out} {part}"
    return re.sub(r"\s{2,}", " ", out).strip()


def _has_garbled_noise(text: str) -> bool:
    """Detect heavily garbled OCR text (high ratio of bizarre non-alnum symbols)."""
    compact = re.sub(r"\s+", "", text)
    if len(compact) < 12:
        return False
    allowed = re.findall(r"[A-Za-z0-9.,;:!?()'\"\-/%$&#@]", compact)
    weird_ratio = 1.0 - (len(allowed) / len(compact))
    return weird_ratio > 0.25


def segment_and_ocr_page(
    page: Any,
    page_num: int,
    assets_dir: Path,
    *,
    dpi: int = 300,
    lang: str = "eng",
    low_conf_threshold: float = 70.0,
    force: bool = False,
) -> dict[str, Any]:
    """Render a single PDF page, segment figures/equations/prose, and OCR via Tesseract TSV.

    Parameters
    ----------
    page:
        PyMuPDF `fitz.Page` / `pymupdf.Page` instance.
    page_num:
        1-based source page number.
    assets_dir:
        Directory where cropped 300 DPI figure and scanned equation PNGs are written.
    dpi:
        Render resolution in DPI (default 300).
    lang:
        Tesseract language code(s) (default `"eng"`).
    low_conf_threshold:
        Mean word confidence threshold (0–100) below which a block is flagged
        `manual_review_required=True` (default 70.0).
    force:
        Bypass the text-layer OCR guardrail (only use for explicit `ocr_mode="force"`).
    """
    if not force:
        try:
            from processors.ocr_guardrail import should_ocr_page

            existing_txt = page.get_text("text") or ""
            nonspace = len(re.sub(r"\s+", "", existing_txt))
            pg_area = max(1.0, float(page.rect.width * page.rect.height))
            img_area = 0.0
            for info in page.get_image_info(xrefs=True) or []:
                b = info.get("bbox")
                if b and len(b) == 4:
                    img_area += max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
            img_ratio = min(1.0, img_area / pg_area)
            weird_cnt = sum(1 for c in re.sub(r"\s+", "", existing_txt) if c == "\ufffd" or 0xE000 <= ord(c) <= 0xF8FF)
            garbled = weird_cnt / max(1, nonspace)
            if not should_ocr_page(nonspace, img_ratio, garbled):
                logger.info(
                    "Skipping Tesseract OCR on page %d (usable text layer: nonspace=%d, img_ratio=%.2f)",
                    page_num,
                    nonspace,
                    img_ratio,
                )
                return {
                    "blocks": [],
                    "figure_count": 0,
                    "equation_image_count": 0,
                    "manual_review_count": 0,
                    "mean_confidence": None,
                    "min_confidence": None,
                    "ocr_skipped_guardrail": True,
                }
        except Exception:
            pass

    assets_path = Path(assets_dir)
    assets_path.mkdir(parents=True, exist_ok=True)
    scale_to_pt = 72.0 / float(dpi)

    # 1. Single-page streaming render -> PIL Image -> immediately release PyMuPDF pixmap
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
    try:
        full_w, full_h = pix.width, pix.height
        pil_img = Image.frombytes("RGB", [full_w, full_h], pix.samples)
    finally:
        del pix

    tmp_png_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f"ocr_p{page_num:04d}_",
            suffix=".png",
            delete=False,
        ) as tf:
            tmp_png_path = Path(tf.name)
        pil_img.save(tmp_png_path, format="PNG")

        # 2. Run Tesseract TSV OCR
        words = _run_tesseract_tsv(tmp_png_path, lang=lang, dpi=dpi, psm=3)
        all_lines = _build_lines(words)

        # Build grayscale NumPy array for ink-map figure & equation crop refinement
        gray_full = np.asarray(pil_img.convert("L"), dtype=np.uint8)

        # 3. Detect non-text diagrams / figures via ink map
        figure_bboxes = _detect_figures_from_ink(gray_full, all_lines, dpi=dpi)

        # Filter out short OCR labels that live strictly inside detected figures (keep captions!)
        prose_lines: list[_OcrLine] = []
        for ln in all_lines:
            in_fig = False
            if not _CAPTION_RE.match(ln.text):
                for fb in figure_bboxes:
                    if _bbox_overlap_ratio((ln.x0, ln.y0, ln.x1, ln.y1), fb) >= 0.45 and len(ln.words) <= 8:
                        in_fig = True
                        break
            if not in_fig:
                prose_lines.append(ln)

        # Compute page typography statistics for heading & equation heuristics
        if prose_lines:
            hs = sorted(ln.median_word_h for ln in prose_lines if ln.median_word_h > 0)
            median_lh = float(hs[len(hs) // 2]) if hs else (12.0 * dpi / 72.0)
            lefts = sorted(ln.x0 for ln in prose_lines)
            rights = sorted(ln.x1 for ln in prose_lines)
            body_left_px = float(lefts[max(0, int(0.15 * len(lefts)))])
            body_right_px = float(rights[min(len(rights) - 1, int(0.85 * len(rights)))])
        else:
            median_lh = 12.0 * dpi / 72.0
            body_left_px = 0.1 * full_w
            body_right_px = 0.9 * full_w

        # 4. Group remaining lines into semantic paragraphs
        paragraphs = _group_lines_into_paragraphs(
            prose_lines,
            median_lh=median_lh,
            body_left_px=body_left_px,
            body_right_px=body_right_px,
            page_w=full_w,
        )

        # Classify suspected display equations first so we know non-equation neighbors for safe clamping
        eq_flags = [
            _is_suspected_equation_paragraph(
                p, body_left_px=body_left_px, body_right_px=body_right_px, page_w=full_w
            )
            for p in paragraphs
        ]
        non_eq_bboxes: list[tuple[int, int, int, int]] = list(figure_bboxes) + [
            (p.x0, p.y0, p.x1, p.y1) for p, is_eq in zip(paragraphs, eq_flags) if not is_eq
        ]

        blocks_out: list[dict[str, Any]] = []
        figure_count = 0
        equation_image_count = 0
        manual_review_count = 0
        all_word_confs: list[float] = []

        # 5. Crop & emit detected figures at full DPI
        saved_figure_entries: list[dict[str, Any]] = []
        for idx, (fx0, fy0, fx1, fy1) in enumerate(figure_bboxes, start=1):
            crop = pil_img.crop((fx0, fy0, fx1, fy1))
            fig_path = assets_path / f"scan_fig_p{page_num:04d}_{idx:02d}.png"
            crop.save(fig_path, format="PNG")
            crop_w, crop_h = crop.size
            del crop
            figure_count += 1
            fig_entry = {
                "block_type": "figure",
                "source_text": "",
                "asset_path": str(fig_path),
                "bbox": [
                    round(fx0 * scale_to_pt, 2),
                    round(fy0 * scale_to_pt, 2),
                    round(fx1 * scale_to_pt, 2),
                    round(fy1 * scale_to_pt, 2),
                ],
                "formatting": {
                    "is_ocr": True,
                    "ocr_engine": "tesseract",
                    "ocr_dpi": dpi,
                    "ocr_confidence": None,
                    "ocr_min_confidence": None,
                    "ocr_word_count": 0,
                    "manual_review_required": False,
                    "manual_review_reason": None,
                    "width": crop_w,
                    "height": crop_h,
                    "dpi": dpi,
                    "bbox": [
                        round(fx0 * scale_to_pt, 2),
                        round(fy0 * scale_to_pt, 2),
                        round(fx1 * scale_to_pt, 2),
                        round(fy1 * scale_to_pt, 2),
                    ],
                },
                "notes": "Diagram/figure cropped from scanned page",
            }
            saved_figure_entries.append(fig_entry)
            blocks_out.append(fig_entry)

        # 6. First pass: crop & emit equation blocks and track their pixel bboxes so orphan
        #    fragments (e.g. fraction denominator '2' or limit '0') inside an equation crop are absorbed!
        saved_eq_px_bboxes: list[tuple[int, int, int, int]] = []
        non_eq_paragraphs: list[_OcrParagraph] = []

        for p, is_eq in zip(paragraphs, eq_flags):
            if not is_eq:
                non_eq_paragraphs.append(p)
                continue

            mean_c = p.mean_conf
            min_c = p.min_conf
            w_count = p.word_count
            equation_image_count += 1
            eq_box = _refine_equation_crop_bbox(
                (p.x0, p.y0, p.x1, p.y1),
                gray_full,
                non_eq_bboxes,
                dpi=dpi,
            )
            saved_eq_px_bboxes.append(eq_box)
            crop = pil_img.crop(eq_box)
            eq_path = assets_path / f"scan_eq_p{page_num:04d}_{equation_image_count:02d}.png"
            crop.save(eq_path, format="PNG")
            crop_w, crop_h = crop.size
            del crop

            manual_review_count += 1
            pt_bbox = [
                round(eq_box[0] * scale_to_pt, 2),
                round(eq_box[1] * scale_to_pt, 2),
                round(eq_box[2] * scale_to_pt, 2),
                round(eq_box[3] * scale_to_pt, 2),
            ]
            raw_hint = " ".join(ln.text for ln in p.lines).strip()
            blocks_out.append(
                {
                    "block_type": "equation",
                    "source_text": raw_hint or f"[Scanned equation on page {page_num}]",
                    "asset_path": str(eq_path),
                    "bbox": pt_bbox,
                    "formatting": {
                        "is_ocr": True,
                        "ocr_engine": "tesseract",
                        "ocr_dpi": dpi,
                        "ocr_confidence": mean_c,
                        "ocr_min_confidence": min_c,
                        "ocr_word_count": w_count,
                        "manual_review_required": True,
                        "manual_review_reason": "scanned_equation_preserved_as_image",
                        "math_mode": "image_fallback",
                        "math_status": "source_preserved",
                        "math_fallback_reason": "scanned_equation_preserved_as_image",
                        "math_requires_verification": True,
                        "source_page": page_num,
                        "width": crop_w,
                        "height": crop_h,
                        "dpi": dpi,
                        "bbox": pt_bbox,
                    },
                    "notes": "Preserved as source equation image for integrity (scanned page; manual verification recommended)",
                }
            )

        # 6b. Detect unmasked centered 2D display equations that Tesseract skipped (0 words)
        unmasked_eq_boxes = _detect_unmasked_equations_from_ink(
            gray_full,
            all_lines,
            figure_bboxes,
            saved_eq_px_bboxes,
            dpi=dpi,
        )
        for raw_eq_box in unmasked_eq_boxes:
            equation_image_count += 1
            eq_box = _refine_equation_crop_bbox(
                raw_eq_box,
                gray_full,
                non_eq_bboxes,
                dpi=dpi,
            )
            saved_eq_px_bboxes.append(eq_box)
            crop = pil_img.crop(eq_box)
            eq_path = assets_path / f"scan_eq_p{page_num:04d}_{equation_image_count:02d}.png"
            crop.save(eq_path, format="PNG")
            crop_w, crop_h = crop.size
            del crop

            manual_review_count += 1
            pt_bbox = [
                round(eq_box[0] * scale_to_pt, 2),
                round(eq_box[1] * scale_to_pt, 2),
                round(eq_box[2] * scale_to_pt, 2),
                round(eq_box[3] * scale_to_pt, 2),
            ]
            blocks_out.append(
                {
                    "block_type": "equation",
                    "source_text": f"[Scanned display equation on page {page_num}]",
                    "asset_path": str(eq_path),
                    "bbox": pt_bbox,
                    "formatting": {
                        "is_ocr": True,
                        "ocr_engine": "tesseract",
                        "ocr_dpi": dpi,
                        "ocr_confidence": None,
                        "ocr_min_confidence": None,
                        "ocr_word_count": 0,
                        "manual_review_required": True,
                        "manual_review_reason": "scanned_equation_preserved_as_image",
                        "math_mode": "image_fallback",
                        "math_status": "source_preserved",
                        "math_fallback_reason": "scanned_equation_preserved_as_image",
                        "math_requires_verification": True,
                        "source_page": page_num,
                        "width": crop_w,
                        "height": crop_h,
                        "dpi": dpi,
                        "bbox": pt_bbox,
                    },
                    "notes": "Preserved as source equation image for integrity (scanned 2D formula unmasked by OCR; manual verification recommended)",
                }
            )

        # 6c. Recover any faded/low-contrast text bands missed by full-page Otsu thresholding
        faded_lines = _recover_faded_text_lines(
            gray_full,
            all_lines,
            list(figure_bboxes) + saved_eq_px_bboxes,
            dpi=dpi,
            lang=lang,
        )
        if faded_lines:
            # Group lines per recovered faded band (block_num) cleanly into coherent paragraphs
            by_band: dict[int, list[_OcrLine]] = {}
            for fl in faded_lines:
                by_band.setdefault(fl.block_num, []).append(fl)
            for b_lines in by_band.values():
                b_lines.sort(key=lambda ln: (ln.y0, ln.x0))
                b_words = [w for ln in b_lines for w in ln.words]
                non_eq_paragraphs.append(
                    _OcrParagraph(
                        lines=b_lines,
                        x0=min(ln.x0 for ln in b_lines),
                        y0=min(ln.y0 for ln in b_lines),
                        x1=max(ln.x1 for ln in b_lines),
                        y1=max(ln.y1 for ln in b_lines),
                        words=b_words,
                    )
                )

        # Second pass: process remaining non-equation paragraphs -> captions, headings, lists, prose
        for p in non_eq_paragraphs:
            # Skip tiny orphan fragments (like fraction denominator '2') already captured inside an equation crop!
            if p.word_count <= 3 and any(
                _bbox_overlap_ratio((p.x0, p.y0, p.x1, p.y1), eb) >= 0.45
                for eb in saved_eq_px_bboxes
            ):
                continue

            mean_c = p.mean_conf
            min_c = p.min_conf
            w_count = p.word_count

            # Regular OCR text block
            for w in p.words:
                all_word_confs.append(w.conf)

            pt_bbox = [
                round(p.x0 * scale_to_pt, 2),
                round(p.y0 * scale_to_pt, 2),
                round(p.x1 * scale_to_pt, 2),
                round(p.y1 * scale_to_pt, 2),
            ]
            first_line = p.lines[0].text.strip()
            joined_prose = _dehyphenate_prose(p.lines)
            if not joined_prose:
                continue

            # Determine block_type: caption -> large heading -> list -> regular heading -> paragraph
            block_type = "paragraph"
            extra_fmt: dict[str, Any] = {}
            source_text = joined_prose
            lh_ratio = p.median_line_height / max(1.0, median_lh)
            is_short_heading_candidate = (
                len(p.lines) <= 2
                and len(joined_prose) <= 130
                and not joined_prose.endswith((".", ";", ",", ":"))
                and any(ch.isupper() for ch in joined_prose[:6])
                and (mean_c >= low_conf_threshold or bool(_HEADING_PREFIX_RE.match(joined_prose)))
            )

            if _CAPTION_RE.match(first_line) and len(joined_prose) <= 320:
                block_type = "caption"
                for fig in saved_figure_entries:
                    fb = fig["bbox"]
                    vdist = min(abs(pt_bbox[1] - fb[3]), abs(fb[1] - pt_bbox[3]))
                    if vdist <= 65.0:
                        extra_fmt["linked_figure_path"] = fig["asset_path"]
                        break
            elif is_short_heading_candidate and lh_ratio >= 1.25:
                # Clearly larger font size takes priority over ordered-list prefix (e.g. "1. Introduction")
                block_type = "heading"
                extra_fmt["heading_level"] = 1 if (lh_ratio >= 1.42 or re.match(r"^(?:Chapter|Part)\s+", joined_prose, re.IGNORECASE)) else 2
            else:
                ordered_hits = sum(1 for ln in p.lines if _ORDERED_LIST_RE.match(ln.text))
                unordered_hits = sum(1 for ln in p.lines if _UNORDERED_LIST_RE.match(ln.text))
                if ordered_hits > 0 and _ORDERED_LIST_RE.match(first_line):
                    block_type = "list"
                    extra_fmt["list_type"] = "ordered"
                    extra_fmt["list_style"] = "decimal"
                    source_text = "\n".join(ln.text.strip() for ln in p.lines)
                elif unordered_hits > 0 and _UNORDERED_LIST_RE.match(first_line):
                    block_type = "list"
                    extra_fmt["list_type"] = "unordered"
                    extra_fmt["list_style"] = "bullet"
                    norm_lines = []
                    for ln in p.lines:
                        m_u = _UNORDERED_LIST_RE.match(ln.text)
                        norm_lines.append(f"- {m_u.group(2).strip()}" if m_u else ln.text.strip())
                    source_text = "\n".join(norm_lines)
                elif is_short_heading_candidate and bool(_HEADING_PREFIX_RE.match(joined_prose)) and len(joined_prose) <= 95 and lh_ratio >= 1.08:
                    block_type = "heading"
                    extra_fmt["heading_level"] = 1 if re.match(r"^(?:Chapter|Part)\s+", joined_prose, re.IGNORECASE) else 2

            # Confidence & garbled noise check
            manual_review = False
            review_reason: Optional[str] = None
            notes: Optional[str] = None
            if mean_c < low_conf_threshold:
                manual_review = True
                review_reason = f"low_ocr_confidence ({mean_c:.1f}%)"
                notes = f"Low OCR confidence ({mean_c:.1f}%, min {min_c:.1f}%); manual review recommended"
            elif _has_garbled_noise(source_text):
                manual_review = True
                review_reason = f"ocr_garbled_text_detected (conf {mean_c:.1f}%)"
                notes = f"Potential OCR noise/garbling detected (conf {mean_c:.1f}%); manual review recommended"

            if manual_review:
                manual_review_count += 1

            fmt: dict[str, Any] = {
                "is_ocr": True,
                "ocr_engine": "tesseract",
                "ocr_dpi": dpi,
                "ocr_confidence": mean_c,
                "ocr_min_confidence": min_c,
                "ocr_word_count": w_count,
                "manual_review_required": manual_review,
                "manual_review_reason": review_reason,
                "bbox": pt_bbox,
                **extra_fmt,
            }

            blocks_out.append(
                {
                    "block_type": block_type,
                    "source_text": source_text,
                    "asset_path": None,
                    "bbox": pt_bbox,
                    "formatting": fmt,
                    "notes": notes,
                }
            )

        # 7. Merge consecutive OCR list blocks of the same list_type separated by a small vertical gap
        blocks_out.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))
        merged_blocks: list[dict[str, Any]] = []
        for blk in blocks_out:
            if (
                blk["block_type"] == "list"
                and merged_blocks
                and merged_blocks[-1]["block_type"] == "list"
                and merged_blocks[-1]["formatting"].get("list_type") == blk["formatting"].get("list_type")
                and (blk["bbox"][1] - merged_blocks[-1]["bbox"][3]) <= 22.0
            ):
                prev = merged_blocks[-1]
                prev["source_text"] = f"{prev['source_text']}\n{blk['source_text']}"
                prev["bbox"] = [
                    min(prev["bbox"][0], blk["bbox"][0]),
                    min(prev["bbox"][1], blk["bbox"][1]),
                    max(prev["bbox"][2], blk["bbox"][2]),
                    max(prev["bbox"][3], blk["bbox"][3]),
                ]
                prev["formatting"]["bbox"] = prev["bbox"]
                w1 = int(prev["formatting"].get("ocr_word_count") or 0)
                w2 = int(blk["formatting"].get("ocr_word_count") or 0)
                c1 = float(prev["formatting"].get("ocr_confidence") or 0.0)
                c2 = float(blk["formatting"].get("ocr_confidence") or 0.0)
                if (w1 + w2) > 0:
                    prev["formatting"]["ocr_confidence"] = round(((c1 * w1) + (c2 * w2)) / (w1 + w2), 2)
                prev["formatting"]["ocr_word_count"] = w1 + w2
                m1 = prev["formatting"].get("ocr_min_confidence")
                m2 = blk["formatting"].get("ocr_min_confidence")
                if m1 is not None and m2 is not None:
                    prev["formatting"]["ocr_min_confidence"] = min(m1, m2)
                if blk["formatting"].get("manual_review_required"):
                    prev["formatting"]["manual_review_required"] = True
                    if not prev["formatting"].get("manual_review_reason"):
                        prev["formatting"]["manual_review_reason"] = blk["formatting"].get("manual_review_reason")
                    if blk.get("notes") and blk["notes"] not in (prev.get("notes") or ""):
                        prev["notes"] = f"{prev['notes']} ; {blk['notes']}" if prev.get("notes") else blk["notes"]
            else:
                merged_blocks.append(blk)

        mean_page_conf = (
            round(sum(all_word_confs) / len(all_word_confs), 2)
            if all_word_confs
            else None
        )

        return {
            "page_num": page_num,
            "blocks": merged_blocks,
            "mean_confidence": mean_page_conf,
            "manual_review_count": manual_review_count,
            "figure_count": figure_count,
            "equation_image_count": equation_image_count,
        }
    finally:
        # Release PIL Image & immediately unlink temp page PNG to keep Termux RAM/disk lean
        try:
            pil_img.close()
        except Exception:
            pass
        if tmp_png_path is not None and tmp_png_path.exists():
            try:
                os.unlink(tmp_png_path)
            except OSError:
                pass
