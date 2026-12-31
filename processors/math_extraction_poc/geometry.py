"""Stage A & B: PyMuPDF raw glyph extraction, geometry normalization, and region detection."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import math
import statistics
from typing import Any, Sequence

import pymupdf as fitz

from processors.math_ir import SymbolStyle
from processors.math_extraction_poc.cmex import assemble_cmex_delimiters
from processors.math_extraction_poc.font_registry import lookup_verified_glyph_mapping
from processors.math_extraction_poc.models import (
    DecisionOutcome,
    ExtractionDecision,
    GlyphBox,
    MathRegionCandidate,
    NormalizedPageGeometry,
    PageGeometryMetadata,
    VectorLine,
    union_bboxes,
)
from processors.math_extraction_poc.publisher_italic_seed import (
    extract_publisher_italic_inline_candidates,
)
from processors.math_extraction_poc.semantic_boundary import (
    analyze_inline_right_boundary,
    analyze_leading_annotation_marker,
    estimate_band_word_space,
    split_adjacent_same_line_expressions,
    trim_boundary_punctuation,
)

MAX_REGION_GLYPHS = 250
MAX_DELIMITER_PAIRS = 200


_GREEK_LOWER = (
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta",
    "iota", "kappa", "lambda", "mu", "nu", "xi", "omicron", "pi", "rho",
    "sigma", "sigma", "tau", "upsilon", "phi", "chi", "psi", "omega",
)
_GREEK_UPPER = (
    "Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta",
    "Iota", "Kappa", "Lambda", "Mu", "Nu", "Xi", "Omicron", "Pi", "Rho",
    "Theta", "Sigma", "Tau", "Upsilon", "Phi", "Chi", "Psi", "Omega",
)

_BMP_MATH_SPECIAL: dict[str, tuple[str, str]] = {
    "\u210e": ("h", SymbolStyle.ITALIC.value),       # Planck constant / italic h
    "\u210b": ("H", SymbolStyle.CALLIGRAPHIC.value),
    "\u2110": ("I", SymbolStyle.CALLIGRAPHIC.value),
    "\u2112": ("L", SymbolStyle.CALLIGRAPHIC.value),
    "\u2113": ("ell", SymbolStyle.ITALIC.value),
    "\u211b": ("R", SymbolStyle.CALLIGRAPHIC.value),
    "\u212c": ("B", SymbolStyle.CALLIGRAPHIC.value),
    "\u2130": ("E", SymbolStyle.CALLIGRAPHIC.value),
    "\u2131": ("F", SymbolStyle.CALLIGRAPHIC.value),
    "\u2133": ("M", SymbolStyle.CALLIGRAPHIC.value),
    "\u2102": ("C", SymbolStyle.BLACKBOARD.value),
    "\u210d": ("H", SymbolStyle.BLACKBOARD.value),
    "\u2115": ("N", SymbolStyle.BLACKBOARD.value),
    "\u2119": ("P", SymbolStyle.BLACKBOARD.value),
    "\u211a": ("Q", SymbolStyle.BLACKBOARD.value),
    "\u211d": ("R", SymbolStyle.BLACKBOARD.value),
    "\u2124": ("Z", SymbolStyle.BLACKBOARD.value),
    "\u210f": ("hbar", SymbolStyle.ITALIC.value),
    "\u2202": ("partial", SymbolStyle.ITALIC.value),
    "\u2207": ("nabla", SymbolStyle.ITALIC.value),
    "\u221e": ("infinity", SymbolStyle.ITALIC.value),
    "\u2212": ("-", SymbolStyle.ITALIC.value),
}

_GREEK_CHAR_MAP: dict[str, str] = {}
for _idx, _name in enumerate(_GREEK_LOWER):
    # U+03B1 (α) through U+03C9 (ω), incl. final sigma U+03C2
    _GREEK_CHAR_MAP[chr(0x03B1 + _idx)] = _name
_GREEK_CHAR_MAP["\u03f5"] = "epsilon"
_GREEK_CHAR_MAP["\u03d5"] = "phi"
_GREEK_CHAR_MAP["\u03d1"] = "theta"
_GREEK_CHAR_MAP["\u03f0"] = "kappa"
_GREEK_CHAR_MAP["\u03f1"] = "rho"
_GREEK_CHAR_MAP["\u03d6"] = "pi"
for _idx, _name in enumerate(("Gamma", "Delta", "Theta", "Lambda", "Xi", "Pi", "Sigma", "Upsilon", "Phi", "Psi", "Omega")):
    # Standard uppercase Greek equivalents in math
    _code_map = {
        "Gamma": "\u0393",
        "Delta": "\u0394",
        "Theta": "\u0398",
        "Lambda": "\u039b",
        "Xi": "\u039e",
        "Pi": "\u03a0",
        "Sigma": "\u03a3",
        "Upsilon": "\u03a5",
        "Phi": "\u03a6",
        "Psi": "\u03a8",
        "Omega": "\u03a9",
    }
    _GREEK_CHAR_MAP[_code_map[_name]] = _name


def _decode_math_alphanum(ch: str) -> tuple[str, str] | None:
    if ch in _BMP_MATH_SPECIAL:
        return _BMP_MATH_SPECIAL[ch]
    cp = ord(ch)

    # Latin Mathematical Alphanumeric ranges (each 26 upper + 26 lower)
    latin_ranges = (
        (0x1D400, SymbolStyle.BOLD.value),
        (0x1D434, SymbolStyle.ITALIC.value),
        (0x1D468, SymbolStyle.BOLD_ITALIC.value),
        (0x1D49C, SymbolStyle.CALLIGRAPHIC.value),
        (0x1D4D0, SymbolStyle.CALLIGRAPHIC.value),
        (0x1D538, SymbolStyle.BLACKBOARD.value),
        (0x1D5A0, SymbolStyle.UPRIGHT.value),
        (0x1D5D4, SymbolStyle.BOLD.value),
        (0x1D608, SymbolStyle.ITALIC.value),
        (0x1D63C, SymbolStyle.BOLD_ITALIC.value),
        (0x1D670, SymbolStyle.UPRIGHT.value),
    )
    for base, style in latin_ranges:
        if base <= cp < base + 26:
            return (chr(ord("A") + (cp - base)), style)
        if base + 26 <= cp < base + 52:
            return (chr(ord("a") + (cp - base - 26)), style)

    # Greek Mathematical Alphanumeric blocks (58 chars each: 25 upper + nabla + 25 lower + partial + variants)
    greek_ranges = (
        (0x1D6A8, SymbolStyle.BOLD.value),
        (0x1D6E2, SymbolStyle.ITALIC.value),
        (0x1D71C, SymbolStyle.BOLD_ITALIC.value),
        (0x1D756, SymbolStyle.BOLD.value),
        (0x1D790, SymbolStyle.BOLD_ITALIC.value),
    )
    for base, style in greek_ranges:
        if base <= cp < base + 58:
            offset = cp - base
            if offset < 25:
                return (_GREEK_UPPER[offset], style)
            if offset == 25:
                return ("nabla", style)
            if 26 <= offset < 51:
                return (_GREEK_LOWER[offset - 26], style)
            if offset == 51:
                return ("partial", style)
            variant_map = {52: "epsilon", 53: "theta", 54: "kappa", 55: "phi", 56: "rho", 57: "pi"}
            return (variant_map.get(offset, ch), style)

    # Mathematical bold/monospace/sans digits -> normalized ASCII digit
    digit_bases = (0x1D7CE, 0x1D7D8, 0x1D7E2, 0x1D7EC, 0x1D7F6)
    for d_base in digit_bases:
        if d_base <= cp < d_base + 10:
            return (chr(ord("0") + (cp - d_base)), SymbolStyle.ITALIC.value)

    if ch in _GREEK_CHAR_MAP:
        return (_GREEK_CHAR_MAP[ch], SymbolStyle.ITALIC.value)

    return None


def decode_math_glyph(text: str, font_name: str = "", font_flags: int = 0) -> tuple[str, str]:
    """Decode Unicode math glyphs into ``(canonical_symbol, SymbolStyle)``.

    Preserves mathematical distinctions: bold vs. italic, Greek, calligraphic,
    blackboard, signs (``−`` -> ``-``), and relation/operator Unicode symbols.
    """
    reg_rec = lookup_verified_glyph_mapping(font_name, text)
    if reg_rec is not None:
        return (reg_rec.expected_symbol, reg_rec.expected_style)

    decoded = _decode_math_alphanum(text)
    if decoded is not None:
        return decoded

    fn = font_name.lower()
    is_bold = bool(font_flags & 16) or ("bold" in fn) or ("-bd" in fn)
    if is_bold:
        return (text, SymbolStyle.BOLD.value)
    return (text, SymbolStyle.ITALIC.value)


def extract_raw_page_geometry(
    page: fitz.Page,
    page_number: int = 1,
) -> tuple[list[GlyphBox], list[VectorLine], dict[str, Any]]:
    """Extract raw GlyphBoxes, VectorLines, and page frame metadata from a PyMuPDF Page."""
    rawdict = page.get_text("rawdict")
    glyphs: list[GlyphBox] = []
    reading_order = 0

    for b_idx, blk in enumerate(rawdict.get("blocks", [])):
        if blk.get("type") != 0:
            continue
        block_id = f"blk_raw_{b_idx:04d}"
        for ln in blk.get("lines", []):
            ldir_raw = ln.get("dir", (1.0, 0.0))
            ldir = (float(ldir_raw[0]), float(ldir_raw[1]))
            pending_space = False
            for sp in ln.get("spans", []):
                font_name = str(sp.get("font") or "")
                font_size = float(sp.get("size") or 10.0)
                font_flags = int(sp.get("flags") or 0)
                sp_chars = sp.get("chars") or []
                span_txt = "".join(ch.get("c", "") for ch in sp_chars)
                for ch in sp_chars:
                    c = ch.get("c", "")
                    if not c:
                        continue
                    if c.isspace():
                        # Preserve explicit PDF whitespace (U+0020, U+2009, U+00A0, etc.) as a
                        # word-boundary signal on the next non-whitespace glyph across spans.
                        pending_space = True
                        continue
                    bb = ch.get("bbox")
                    orig = ch.get("origin") or (0.0, float(bb[3]))
                    if not bb or len(bb) != 4:
                        continue
                    glyphs.append(
                        GlyphBox(
                            glyph_id=f"p{page_number}_g{reading_order:05d}",
                            text=c,
                            bbox=(float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])),
                            baseline_y=float(orig[1]),
                            font_size=font_size,
                            font_name=font_name,
                            font_flags=font_flags,
                            page_number=page_number,
                            reading_order=reading_order,
                            line_dir=ldir,
                            block_id=block_id,
                            source_text=span_txt,
                            explicit_space_before=pending_space,
                        )
                    )
                    pending_space = False
                    reading_order += 1

    vector_lines: list[VectorLine] = []
    seen_line_keys: set[tuple[float, float, float, float, str]] = set()
    for d_idx, dr in enumerate(page.get_drawings()):
        rect = dr.get("rect")
        if rect is None:
            continue
        x0, y0, x1, y1 = float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)
        w = max(0.0, x1 - x0)
        h = max(0.0, y1 - y0)
        stroke_w = float(dr.get("width") or 0.0)

        orientation: str | None = None
        if w >= 2.5 and h <= 4.0 and (h <= 0.45 * w or stroke_w > 0.0):
            orientation = "horizontal"
        elif h >= 4.0 and w <= 4.0 and (w <= 0.45 * h or stroke_w > 0.0):
            orientation = "vertical"

        if orientation is None:
            continue

        key = (round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2), orientation)
        if key in seen_line_keys:
            continue
        seen_line_keys.add(key)
        vector_lines.append(
            VectorLine(
                line_id=f"p{page_number}_vl{len(vector_lines):04d}",
                bbox=(x0, y0, x1, y1),
                stroke_width=stroke_w,
                page_number=page_number,
                orientation=orientation,
            )
        )

    page_info = {
        "rotation": int(getattr(page, "rotation", 0) or 0),
        "mediabox": tuple(float(v) for v in page.mediabox),
        "cropbox": tuple(float(v) for v in page.cropbox),
        "page_rect": tuple(float(v) for v in page.rect),
    }
    return glyphs, vector_lines, page_info


def _dominant_dir_angle(glyphs: Sequence[GlyphBox]) -> int:
    if not glyphs:
        return 0
    angles: dict[int, int] = {0: 0, 90: 0, 180: 0, 270: 0}
    for g in glyphs:
        dx, dy = g.line_dir
        if dx >= 0.7:
            angles[0] += 1
        elif dy >= 0.7:
            angles[90] += 1
        elif dx <= -0.7:
            angles[180] += 1
        elif dy <= -0.7:
            angles[270] += 1
    return max(angles.items(), key=lambda kv: kv[1])[0]


def _transform_bbox(
    bbox: tuple[float, float, float, float],
    angle: int,
    page_w: float,
    page_h: float,
) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = bbox
    if angle == 0:
        return bbox
    if angle == 90:
        # Reading top-to-bottom dir=(0, 1) -> map (x, y) to (y, page_w - x)
        nx0, nx1 = y0, y1
        ny0, ny1 = page_w - x1, page_w - x0
        return (min(nx0, nx1), min(ny0, ny1), max(nx0, nx1), max(ny0, ny1))
    if angle == 270:
        # Reading bottom-to-top dir=(0, -1) -> map (x, y) to (page_h - y, x)
        nx0, nx1 = page_h - y1, page_h - y0
        ny0, ny1 = x0, x1
        return (min(nx0, nx1), min(ny0, ny1), max(nx0, nx1), max(ny0, ny1))
    if angle == 180:
        nx0, nx1 = page_w - x1, page_w - x0
        ny0, ny1 = page_h - y1, page_h - y0
        return (min(nx0, nx1), min(ny0, ny1), max(nx0, nx1), max(ny0, ny1))
    return bbox


def detect_column_gutter(
    glyphs: Sequence[GlyphBox],
    page_width: float,
) -> float | None:
    """Detect a clean two-column vertical gutter in the center band of the page."""
    if len(glyphs) < 20 or page_width <= 100.0:
        return None

    mid_lo = 0.35 * page_width
    mid_hi = 0.65 * page_width
    step = 4.0
    best_gutter: float | None = None
    best_score = -1.0

    # Cluster glyphs by horizontal bands (each ~12pt) to avoid title-span distortion
    band_spans: dict[int, list[tuple[float, float]]] = {}
    for g in glyphs:
        band_idx = int(round(g.cy / 10.0))
        band_spans.setdefault(band_idx, []).append((g.x0, g.x1))

    x_cursor = mid_lo
    while x_cursor <= mid_hi:
        left_count = 0
        right_count = 0
        crossing = 0
        for g in glyphs:
            if g.x1 <= x_cursor - 5.0:
                left_count += 1
            elif g.x0 >= x_cursor + 5.0:
                right_count += 1
            else:
                crossing += 1

        if left_count >= 10 and right_count >= 10 and crossing <= max(1, int(0.02 * len(glyphs))):
            # Verify there is an actual vertical whitespace corridor with balanced dual-side rows
            left_bands = sum(1 for spans in band_spans.values() if any(s1 <= x_cursor - 5.0 for _, s1 in spans))
            right_bands = sum(1 for spans in band_spans.values() if any(s0 >= x_cursor + 5.0 for s0, _ in spans))
            if left_bands >= 2 and right_bands >= 2:
                score = float(min(left_count, right_count)) - 20.0 * crossing - 0.1 * abs(x_cursor - 0.5 * page_width)
                if score > best_score:
                    best_score = score
                    best_gutter = x_cursor
        x_cursor += step

    return best_gutter


def normalize_page_geometry(
    raw_glyphs: Sequence[GlyphBox],
    raw_lines: Sequence[VectorLine],
    *,
    page_number: int = 1,
    rotation: int = 0,
    mediabox: tuple[float, float, float, float] = (0.0, 0.0, 595.0, 842.0),
    cropbox: tuple[float, float, float, float] = (0.0, 0.0, 595.0, 842.0),
    page_rect: tuple[float, float, float, float] = (0.0, 0.0, 595.0, 842.0),
) -> NormalizedPageGeometry:
    """Normalize coordinates into upright top-down reading space without dropping any glyphs."""
    page_w = max(1.0, page_rect[2] - page_rect[0])
    page_h = max(1.0, page_rect[3] - page_rect[1])
    dir_angle = _dominant_dir_angle(raw_glyphs)

    norm_glyphs: list[GlyphBox] = []
    for g in raw_glyphs:
        n_bbox = _transform_bbox(g.bbox, dir_angle, page_w, page_h)
        if dir_angle == 0:
            n_baseline = g.baseline_y
        elif dir_angle == 90:
            n_baseline = n_bbox[3] - 0.15 * (n_bbox[3] - n_bbox[1])
        elif dir_angle == 270:
            n_baseline = n_bbox[3] - 0.15 * (n_bbox[3] - n_bbox[1])
        else:
            n_baseline = page_h - g.baseline_y
        norm_glyphs.append(
            GlyphBox(
                glyph_id=g.glyph_id,
                text=g.text,
                bbox=n_bbox,
                baseline_y=n_baseline,
                font_size=g.font_size,
                font_name=g.font_name,
                font_flags=g.font_flags,
                page_number=g.page_number,
                reading_order=g.reading_order,
                line_dir=(1.0, 0.0),
                block_id=g.block_id,
                source_text=g.source_text,
                explicit_space_before=g.explicit_space_before,
            )
        )

    norm_lines: list[VectorLine] = []
    for vl in raw_lines:
        n_bbox = _transform_bbox(vl.bbox, dir_angle, page_w, page_h)
        orient = vl.orientation
        if dir_angle in (90, 270):
            orient = "vertical" if vl.orientation == "horizontal" else "horizontal"
        norm_lines.append(
            VectorLine(
                line_id=vl.line_id,
                bbox=n_bbox,
                stroke_width=vl.stroke_width,
                page_number=vl.page_number,
                orientation=orient,
            )
        )

    eff_w = page_h if dir_angle in (90, 270) else page_w
    eff_h = page_w if dir_angle in (90, 270) else page_h
    sizes = [g.font_size for g in norm_glyphs if g.font_size > 0]
    body_sz = float(statistics.median(sizes)) if sizes else 11.0
    gutter_x = detect_column_gutter(norm_glyphs, eff_w)
    norm_angle = (rotation + dir_angle) % 360 if dir_angle else (0 if rotation else 0)

    metadata = PageGeometryMetadata(
        page_number=page_number,
        rotation=rotation,
        mediabox=mediabox,
        cropbox=cropbox,
        page_rect=(0.0, 0.0, eff_w, eff_h),
        cropbox_offset=(cropbox[0] - mediabox[0], cropbox[1] - mediabox[1]),
        normalized_angle=norm_angle if dir_angle == 0 else dir_angle,
        body_font_size=body_sz,
        column_gutter_x=gutter_x,
        column_count=2 if gutter_x is not None else 1,
    )
    return NormalizedPageGeometry(
        metadata=metadata,
        glyphs=tuple(norm_glyphs),
        vector_lines=tuple(norm_lines),
        dropped_glyph_count=0,
    )


def _is_prose_alpha_char(c: str) -> bool:
    return c.isascii() and c.isalpha()


def _has_burmese_char(text: str) -> bool:
    return any("\u1000" <= c <= "\u109f" for c in text)


_COMMON_INLINE_MATH_ASCII = frozenset(
    {
        "in", "and", "or", "dx", "dy", "dt", "dz", "du", "dv",
        "if", "ln", "lg", "tr", "id", "re", "im",
    }
)

_KNOWN_MATH_FUNC_WORDS = frozenset(
    {
        "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan",
        "sinh", "cosh", "tanh", "coth", "log", "exp", "lim", "sup", "inf",
        "max", "min", "arg", "argmax", "argmin", "det", "dim", "ker", "deg",
        "gcd", "lcm", "diag", "rank", "mod", "sgn", "sign", "softmax", "sigmoid",
        "relu", "var", "cov", "grad", "div", "curl", "uniform",
    }
)

_PROSE_STOPWORDS = frozenset(
    {
        "the", "and", "with", "that", "from", "this", "where", "when", "which",
        "have", "into", "using", "each", "then", "such", "also", "only", "for",
        "are", "was", "were", "been", "will", "would", "can", "may", "must",
        "given", "because", "therefore", "means", "practice", "version", "rather",
        "constrained", "than", "full", "dependent", "both", "more", "most",
        "other", "some", "these", "those", "here", "there", "about", "after",
        "before", "between", "under", "over", "through", "since", "while",
        "note", "show", "shows", "shown", "table", "figure", "section",
    }
)


def _cluster_horizontal_bands(glyphs: Sequence[GlyphBox], body_sz: float) -> list[list[GlyphBox]]:
    """Group glyphs into visual horizontal lines sorted left-to-right."""
    if not glyphs:
        return []
    ordered = sorted(glyphs, key=lambda g: (g.cy, g.x0))
    bands: list[list[GlyphBox]] = []
    band_cys: list[float] = []
    y_tol = max(3.5, 0.45 * body_sz)
    for g in ordered:
        best_idx = -1
        best_dist = y_tol + 1.0
        for idx, bcy in enumerate(band_cys):
            d = abs(g.cy - bcy)
            if d <= y_tol and d < best_dist:
                best_dist = d
                best_idx = idx
        if best_idx >= 0:
            bands[best_idx].append(g)
            band_cys[best_idx] = sum(x.cy for x in bands[best_idx]) / len(bands[best_idx])
        else:
            bands.append([g])
            band_cys.append(g.cy)

    for b in bands:
        b.sort(key=lambda g: (g.x0, g.cy))
    bands.sort(key=lambda b: min(g.y0 for g in b))
    return bands


def _is_prose_band(band: Sequence[GlyphBox], body_sz: float) -> bool:
    """Multi-signal prose detector independent of fragile font-name heuristics."""
    if not band:
        return False
    band_txt = "".join(g.text for g in band)
    if _has_burmese_char(band_txt):
        return True

    # Group horizontally close ASCII alphabetic chars into words across ordinary AND CMR/Times fonts
    # unless rendered in explicit symbolic/math-italic/blackboard font styles.
    band_fs = statistics.median(g.font_size for g in band)
    words: list[str] = []
    cur_word: list[str] = []
    prev_x1: float | None = None
    space_gap = max(1.2, 0.16 * band_fs)
    for g in sorted(band, key=lambda x: x.x0):
        fn_low = g.font_name.lower().split("+", 1)[-1]
        is_explicit_sym_font = (
            fn_low.startswith("cmmi")
            or fn_low.startswith("cmsy")
            or fn_low.startswith("cmex")
            or fn_low.startswith("msbm")
            or fn_low.startswith("msam")
            or "math" in fn_low
        )
        # Treat multi-char tokens directly or contiguous ASCII alpha sequences in text/roman fonts as candidate words
        is_alpha_run = (not is_explicit_sym_font) and bool(g.text) and all(_is_prose_alpha_char(ch) for ch in g.text)
        if is_alpha_run and len(g.text) >= 2:
            if cur_word:
                words.append("".join(cur_word))
                cur_word = []
            words.append(g.text)
            prev_x1 = None
        elif is_alpha_run:
            if prev_x1 is not None and (g.x0 - prev_x1) > space_gap and cur_word:
                words.append("".join(cur_word))
                cur_word = []
            cur_word.append(g.text)
            prev_x1 = g.x1
        else:
            if cur_word:
                words.append("".join(cur_word))
                cur_word = []
            prev_x1 = None
    if cur_word:
        words.append("".join(cur_word))

    non_math_words = [
        w
        for w in words
        if w.lower() not in _KNOWN_MATH_FUNC_WORDS
        and (len(w) >= 3 or (len(w) == 2 and w.lower() not in _COMMON_INLINE_MATH_ASCII))
    ]
    ge3_words = [w for w in non_math_words if len(w) >= 3]
    stopword_hits = sum(1 for w in words if w.lower() in _PROSE_STOPWORDS)

    has_relation = any(g.text in ("=", "≠", "≤", "≥", "≈", "≡", "∈", "∉", "⊂", "⊆") for g in band)
    has_ascii_op = any(g.text in ("+", "-", "−", "^", "_", "/", "*") for g in band)
    has_delims = any(g.text in ("(", ")", "[", "]", "{", "}") for g in band)
    has_math_glyph = any(g.is_math_font or (ord(c) > 127 and c.isalpha()) for g in band for c in g.text)
    has_sentence_punct = any(g.text in (";", ":") or (g.text == "." and g.font_size >= 0.85 * band_fs) for g in band)
    alpha_cnt = sum(1 for g in band if g.text and _is_prose_alpha_char(g.text[0]))

    if len(ge3_words) >= 3 or stopword_hits >= 2:
        return True
    if len(non_math_words) >= 2 and (stopword_hits >= 1 or has_sentence_punct or not (has_relation and has_ascii_op)):
        return True
    # Operator-free ordinary-font heading/diagram label (e.g. "Sigmoid Function", "Long inputs")
    if (not has_relation) and (not has_ascii_op) and (not has_delims) and (not has_math_glyph):
        if len(ge3_words) >= 2 or any(len(w) >= 5 for w in ge3_words):
            return True
    if len(band) >= 16 and (alpha_cnt / len(band)) >= 0.72 and not has_relation:
        return True
    return False


_INLINE_REL_CHARS = frozenset({"=", "≠", "≤", "≥", "<", ">", "≈", "≡", "∈", "∉", "⊂", "⊆", "→", "⇒", "⇔"})
_INLINE_OP_CHARS = frozenset({"+", "-", "−", "*", "·", "∙", "/", "×", "∘", "⊙", "⊗", "⊘", "∪", "∩", "∼"})
_INLINE_OPEN_DELIMS = frozenset({"(", "[", "{"})
_INLINE_CLOSE_DELIMS = frozenset({")", "]", "}"})


def _is_caption_separator_bar(idx: int, band_sorted: Sequence[GlyphBox], body_sz: float) -> bool:
    """Return True when band_sorted[idx] is '|' used in 'Figure N | ...' or prose rather than math."""
    g = band_sorted[idx]
    if g.text not in ("|", "\u2016"):
        return False
    left_txt = "".join(x.text for x in band_sorted[max(0, idx - 10) : idx]).lower()
    right_txt = "".join(x.text for x in band_sorted[idx + 1 : idx + 12]).lower()
    if any(k in left_txt for k in ("figure", "fig.", "table", "tab.", "step", "algorithm")):
        return True
    # Check if immediately flanked on either side by a multi-letter non-math prose word
    left_alpha = "".join(x.text for x in band_sorted[max(0, idx - 6) : idx] if x.text.isascii() and x.text.isalpha())
    right_alpha = "".join(x.text for x in band_sorted[idx + 1 : idx + 7] if x.text.isascii() and x.text.isalpha())
    if (len(left_alpha) >= 4 and left_alpha.lower() not in _KNOWN_MATH_FUNC_WORDS) or (
        len(right_alpha) >= 4 and right_alpha.lower() not in _KNOWN_MATH_FUNC_WORDS
    ):
        return True
    return False


def _is_italic_style(g: GlyphBox) -> bool:
    """Detect italic typography from PDF font flags or common publisher font-name suffixes."""
    if g.is_italic:
        return True
    fn = g.font_name.lower()
    base = fn.split("+", 1)[-1]
    return (
        base.endswith(".i")
        or "-it" in base
        or "ital" in base
        or "slant" in base
        or base.endswith("-i")
    )


def _identify_prose_barrier_ids(band_sorted: Sequence[GlyphBox], band_fs: float) -> set[str]:
    """Identify non-math-font multi-letter English prose word glyph IDs that block inline expansion.

    Explicit source whitespace (`explicit_space_before`) and upright/italic font-style transitions
    split adjacent plain-alpha runs so a prose word cannot swallow an adjacent math variable across
    tight kerning gaps (e.g. `value` + `g` separated by a 1.02pt space in Nature/HardingText).
    """
    word_gap = max(1.4, 0.16 * band_fs)
    groups: list[list[GlyphBox]] = []
    cur: list[GlyphBox] = []
    for g in band_sorted:
        is_plain_alpha = (
            (not g.is_math_font)
            and bool(g.text)
            and all(_is_prose_alpha_char(ch) for ch in g.text)
        )
        if is_plain_alpha:
            style_transition = (
                bool(cur)
                and g.font_name != cur[-1].font_name
                and _is_italic_style(g) != _is_italic_style(cur[-1])
            )
            script_transition = (
                bool(cur)
                and min(g.font_size, cur[-1].font_size) <= 0.88 * band_fs
                and abs(g.baseline_y - cur[-1].baseline_y) >= 0.12 * max(g.font_size, cur[-1].font_size)
            )
            if (
                cur
                and (not g.explicit_space_before)
                and (not style_transition)
                and (not script_transition)
                and (g.x0 - cur[-1].x1) <= word_gap
                and abs(g.baseline_y - cur[-1].baseline_y) <= max(2.2, 0.25 * band_fs)
            ):
                cur.append(g)
            else:
                if cur:
                    groups.append(cur)
                cur = [g]
        else:
            if cur:
                groups.append(cur)
                cur = []
    if cur:
        groups.append(cur)

    idx_by_id = {g.glyph_id: i for i, g in enumerate(band_sorted)}
    barriers: set[str] = set()
    for grp in groups:
        word = "".join(x.text for x in grp)
        low = word.lower()
        if len(word) < 2:
            continue
        if low in ("dx", "dy", "dt", "dz", "du", "dv"):
            continue
        # Keep known upright math functions (`softmax`, `sin`, `log`, etc.) eligible when followed by '(' or math arg
        if low in _KNOWN_MATH_FUNC_WORDS:
            last_i = idx_by_id.get(grp[-1].glyph_id, len(band_sorted) - 1)
            nxt = band_sorted[last_i + 1] if (last_i + 1) < len(band_sorted) else None
            if nxt is not None and (nxt.text in ("(", "[") or nxt.is_math_font) and (nxt.x0 - grp[-1].x1) <= max(6.0, 0.65 * band_fs):
                continue
        for g in grp:
            barriers.add(g.glyph_id)
    return barriers


def _is_math_atom_or_delim(g: GlyphBox, barriers: set[str]) -> bool:
    if g.glyph_id in barriers or not g.text or g.text.isspace():
        return False
    if g.is_math_font:
        return True
    ch = g.text[0]
    return ch.isalnum() or ch in _INLINE_OPEN_DELIMS or ch in _INLINE_CLOSE_DELIMS or ch in _INLINE_OP_CHARS or ch in _INLINE_REL_CHARS


def _select_same_line_context_glyphs(
    region_glyphs: Sequence[GlyphBox],
    pool_glyphs: Sequence[GlyphBox],
    body_sz: float,
) -> tuple[GlyphBox, ...]:
    """Select same-block, same-column co-line glyphs outside a region for UI-04 line context."""
    if not region_glyphs or not pool_glyphs or body_sz <= 0.0:
        return ()
    block_ids = {g.block_id for g in region_glyphs}
    if len(block_ids) != 1:
        return ()
    req_block = next(iter(block_ids))
    if req_block is None:
        return ()

    reg_ids = {g.glyph_id for g in region_glyphs}
    reg_y0 = min(g.y0 for g in region_glyphs)
    reg_y1 = max(g.y1 for g in region_glyphs)
    selected = [
        g
        for g in pool_glyphs
        if g.glyph_id not in reg_ids
        and g.block_id == req_block
        and bool(g.text)
        and not g.text.isspace()
        and g.font_size >= 0.78 * body_sz
        and g.y1 >= reg_y0 - 0.35 * body_sz
        and g.y0 <= reg_y1 + 0.35 * body_sz
    ]
    return tuple(sorted(selected, key=lambda g: (g.x0, g.y0)))


def _extract_inline_regions_from_band(
    band: Sequence[GlyphBox],
    all_column_glyphs: Sequence[GlyphBox],
    body_sz: float,
    column_index: int,
    page_number: int,
    start_seq: int,
    already_consumed_ids: set[str] | None = None,
    *,
    col_lines: Sequence[VectorLine] = (),
    current_band_idx: int | None = None,
    band_id_of_glyph: dict[str, int] | None = None,
    band_baseline: dict[int, float] | None = None,
    band_fs_map: dict[int, float] | None = None,
    band_size_map: dict[int, int] | None = None,
    band_is_prose: dict[int, bool] | None = None,
    frac_owned_glyphs: dict[str, tuple[str, int, float]] | None = None,
    active_frac_bars: dict[str, tuple[VectorLine, int, tuple[GlyphBox, ...]]] | None = None,
    all_prose_barrier_ids: set[str] | None = None,
    prior_band_trailing_hyphen: bool = False,
) -> tuple[list[MathRegionCandidate], set[str]]:
    """Extract contiguous inline math runs inside a prose line with conservative mixed-font support."""
    consumed_prior = already_consumed_ids or set()
    band_sorted = sorted(
        (g for g in band if g.glyph_id not in consumed_prior and bool(g.text) and not g.text.isspace()),
        key=lambda g: (g.x0, g.cy),
    )
    if not band_sorted:
        return ([], set())

    band_fs = statistics.median(g.font_size for g in band_sorted)
    barriers = _identify_prose_barrier_ids(band_sorted, band_fs)
    line_word_space = estimate_band_word_space(band_sorted, band_fs)

    # 1. Identify conservative seed anchors (math-font tokens or explicit inline relations flanked by math atoms)
    seed_indices: set[int] = set()
    max_adj_gap = max(9.5, 0.95 * band_fs)
    base_align_tol = max(3.5, 0.42 * band_fs)

    for idx, g in enumerate(band_sorted):
        if g.glyph_id in barriers:
            continue
        if g.is_math_font:
            if g.text in (",", ".", ";", ":"):
                continue
            if _is_caption_separator_bar(idx, band_sorted, band_fs):
                continue
            seed_indices.add(idx)
        elif g.text in _INLINE_REL_CHARS and 0 < idx < (len(band_sorted) - 1):
            prev_g = band_sorted[idx - 1]
            next_g = band_sorted[idx + 1]
            if (
                _is_math_atom_or_delim(prev_g, barriers)
                and _is_math_atom_or_delim(next_g, barriers)
                and (g.x0 - prev_g.x1) <= max_adj_gap
                and (next_g.x0 - g.x1) <= max_adj_gap
            ):
                seed_indices.add(idx)

    prose_barriers_global = all_prose_barrier_ids or set()
    band_base = statistics.median(g.baseline_y for g in band_sorted)
    by0 = min(g.y0 for g in band_sorted)
    by1 = max(g.y1 for g in band_sorted)

    def _is_owned_by_other_band_or_fraction(sg: GlyphBox, *, allow_frac_in_band: bool = False) -> bool:
        if frac_owned_glyphs is not None and sg.glyph_id in frac_owned_glyphs:
            _, frac_band, bar_cy = frac_owned_glyphs[sg.glyph_id]
            if current_band_idx is not None and frac_band != current_band_idx:
                return True
            if not allow_frac_in_band and not (by0 - 0.15 * band_fs <= bar_cy <= by1 + 0.15 * band_fs):
                return True
        if (
            current_band_idx is not None
            and band_id_of_glyph is not None
            and band_baseline is not None
            and band_fs_map is not None
            and band_size_map is not None
            and band_is_prose is not None
        ):
            other_b = band_id_of_glyph.get(sg.glyph_id)
            if other_b is not None and other_b != current_band_idx:
                is_other_line = band_is_prose.get(other_b, False) or (
                    band_size_map.get(other_b, 0) >= 3 and band_fs_map.get(other_b, 0.0) >= 0.78 * band_fs
                )
                if is_other_line:
                    ob_base = band_baseline[other_b]
                    ob_fs = max(1.0, band_fs_map[other_b])
                    if abs(sg.baseline_y - ob_base) <= 0.48 * ob_fs and abs(sg.baseline_y - ob_base) < abs(sg.baseline_y - band_base):
                        return True
        return False

    if not seed_indices:
        return extract_publisher_italic_inline_candidates(
            band_sorted,
            all_column_glyphs,
            barriers=barriers,
            all_prose_barrier_ids=prose_barriers_global,
            consumed_ids=consumed_prior,
            band_fs=band_fs,
            line_word_space=line_word_space,
            page_number=page_number,
            column_index=column_index,
            start_seq=start_seq,
            is_owned_other_fn=_is_owned_by_other_band_or_fraction,
            select_line_context_fn=_select_same_line_context_glyphs,
            prior_band_trailing_hyphen=prior_band_trailing_hyphen,
            active_frac_bars=active_frac_bars,
            band_is_prose=band_is_prose,
            col_lines=col_lines,
        )

    # 2. Expand conservatively left and right across compatible mixed-font operands/operators/delimiters
    selected_idx: set[int] = set(seed_indices)
    ambiguous_nodes: dict[int, tuple[float, float]] = {}  # idx -> (baseline_delta, font_ratio)

    def _can_bridge(cur_g: GlyphBox, cand_i: int, gap: float) -> bool:
        cg = band_sorted[cand_i]
        if cg.glyph_id in barriers or not cg.text or cg.text.isspace():
            return False
        if gap < -2.0 or gap > max_adj_gap:
            return False
        if cg.text in (";", ":", "?", "!", '"', "'", "\u201c", "\u201d", "\u2018", "\u2019", "\u2022"):
            return False
        if cg.text == ".":
            # Only decimal point between two digits (`2.2`, `1.95`)
            has_left_d = cand_i > 0 and band_sorted[cand_i - 1].text.isdigit()
            has_right_d = (cand_i + 1) < len(band_sorted) and band_sorted[cand_i + 1].text.isdigit()
            if not (has_left_d and has_right_d):
                return False
        if cg.text == ",":
            # Comma allowed only if not adjacent to prose barrier on the outside (e.g. `tau = 0, and`)
            nxt_is_prose = (cand_i + 1) < len(band_sorted) and (band_sorted[cand_i + 1].glyph_id in barriers)
            prv_is_prose = cand_i > 0 and (band_sorted[cand_i - 1].glyph_id in barriers)
            if nxt_is_prose or prv_is_prose:
                return False
        if cg.text in ("a", "A", "I") and (not cg.is_math_font):
            # Single-letter English words only allowed adjacent to math op/rel or inside delimiter group
            if cur_g.text not in _INLINE_OP_CHARS and cur_g.text not in _INLINE_REL_CHARS and cur_g.text not in _INLINE_OPEN_DELIMS:
                nxt_op = (cand_i + 1) < len(band_sorted) and (band_sorted[cand_i + 1].text in _INLINE_OP_CHARS or band_sorted[cand_i + 1].text in _INLINE_REL_CHARS)
                if not nxt_op:
                    return False

        is_small_script = cg.font_size <= 0.88 * band_fs and abs(cg.cy - cur_g.cy) <= 0.85 * band_fs and gap <= 0.65 * band_fs
        dy_base = abs(cg.baseline_y - cur_g.baseline_y)
        if dy_base <= base_align_tol or is_small_script:
            return True
        if cg.font_size > 0.88 * band_fs and dy_base <= 1.15 * band_fs and (
            cg.text.isalnum() or cg.text in _INLINE_OP_CHARS or cg.text in _INLINE_REL_CHARS
        ):
            ambiguous_nodes[cand_i] = (round(cg.baseline_y - cur_g.baseline_y, 2), round(cg.font_size / max(1.0, band_fs), 2))
            return True
        return False

    for s_idx in sorted(seed_indices):
        # Expand right
        cur_i = s_idx
        while (cur_i + 1) < len(band_sorted):
            nxt_i = cur_i + 1
            gap = band_sorted[nxt_i].x0 - band_sorted[cur_i].x1
            if _can_bridge(band_sorted[cur_i], nxt_i, gap):
                selected_idx.add(nxt_i)
                cur_i = nxt_i
            else:
                break
        # Expand left
        cur_i = s_idx
        while (cur_i - 1) >= 0:
            prv_i = cur_i - 1
            gap = band_sorted[cur_i].x0 - band_sorted[prv_i].x1
            if _can_bridge(band_sorted[cur_i], prv_i, gap):
                selected_idx.add(prv_i)
                cur_i = prv_i
            else:
                break

    # Partition selected indices into contiguous runs respecting prose barriers and inline gap limits
    sorted_sel = sorted(selected_idx)
    raw_runs: list[list[int]] = [[sorted_sel[0]]]
    for si in sorted_sel[1:]:
        prev_si = raw_runs[-1][-1]
        has_barrier_between = any(band_sorted[k].glyph_id in barriers for k in range(prev_si + 1, si))
        gap = band_sorted[si].x0 - band_sorted[prev_si].x1
        if (not has_barrier_between) and (si == prev_si + 1 or gap <= max_adj_gap):
            raw_runs[-1].append(si)
        else:
            raw_runs.append([si])

    # Trim unmatched non-math-font outer delimiters/trailing commas/periods (prose punctuation bleed guard)

    def _is_valid_inline_script_attachment(sg: GlyphBox, rg: GlyphBox) -> bool:
        if (
            rg.text in _INLINE_REL_CHARS
            or rg.text in _INLINE_OP_CHARS
            or rg.text in _INLINE_OPEN_DELIMS
            or rg.text in (",", ".", ";", ":")
        ):
            return False
        gap = sg.x0 - rg.x1
        if not (-0.18 * band_fs <= gap <= 0.55 * band_fs):
            return False
        # Require tighter vertical script placement relative to anchor base rg (not arbitrary cross-line span)
        is_sup = (
            0.14 * band_fs <= (rg.baseline_y - sg.baseline_y) <= 0.85 * band_fs
            and sg.y1 >= rg.y0 - 0.25 * band_fs
            and sg.y1 <= rg.y1 + 0.05 * band_fs
        )
        is_sub = (
            0.10 * band_fs <= (sg.baseline_y - rg.baseline_y) <= 0.65 * band_fs
            and sg.y0 <= rg.y1 + 0.12 * band_fs
            and sg.y0 >= rg.y0 - 0.05 * band_fs
        )
        return is_sup or is_sub

    col_script_cands = [
        g
        for g in all_column_glyphs
        if g.glyph_id not in consumed_prior
        and g.font_size <= 0.88 * band_fs
        and g.y1 >= by0 - 0.55 * band_fs
        and g.y0 <= by1 + 0.55 * band_fs
        and not _is_owned_by_other_band_or_fraction(g)
    ]
    col_offband_sym_cands = [
        g
        for g in all_column_glyphs
        if g.glyph_id not in {x.glyph_id for x in band_sorted}
        and g.y1 >= by0 - 1.15 * band_fs
        and g.y0 <= by1 + 0.55 * band_fs
        and any(c in ("\u221a", "\u2211", "\u220f", "\u222b", "\u222e") for c in g.text)
    ]
    col_offband_full_cands = [
        g
        for g in all_column_glyphs
        if g.glyph_id not in consumed_prior
        and g.glyph_id not in {x.glyph_id for x in band_sorted}
        and g.font_size > 0.88 * band_fs
        and base_align_tol < abs(g.baseline_y - band_base) <= 1.15 * band_fs
        and (g.text.isalnum() or g.text in _INLINE_OP_CHARS or g.text in _INLINE_REL_CHARS)
        and not _is_owned_by_other_band_or_fraction(g)
    ]

    candidates: list[MathRegionCandidate] = []
    consumed: set[str] = set()
    seq = start_seq

    for idx_run in raw_runs:
        while idx_run and band_sorted[idx_run[0]].text in (",", ".", ";", ":") and (not band_sorted[idx_run[0]].is_math_font):
            idx_run.pop(0)
        while idx_run and band_sorted[idx_run[-1]].text in (",", ".", ";", ":") and (not band_sorted[idx_run[-1]].is_math_font):
            idx_run.pop()
        while idx_run and band_sorted[idx_run[-1]].text in (";", ":", ",", "."):
            # Also trim trailing math-font punctuation (`f(x) = 0.` or `a = 1:`) when not inside decimal number
            last_i = idx_run[-1]
            if band_sorted[last_i].text == "." and len(idx_run) >= 2 and band_sorted[idx_run[-2]].text.isdigit():
                # Equation-ending period after digits in inline sentence is punctuation, not decimal (`2.2` keeps middle dot)
                idx_run.pop()
                continue
            if band_sorted[last_i].text in (";", ":"):
                idx_run.pop()
                continue
            if band_sorted[last_i].text in (",", ".") and (
                last_i + 1 >= len(band_sorted)
                or band_sorted[last_i + 1].glyph_id in barriers
                or not band_sorted[last_i + 1].text.isdigit()
            ):
                idx_run.pop()
                continue
            break
        if not idx_run:
            continue

        # Trim unmatched outer prose parens (`(with gamma = 2.2)` -> `gamma = 2.2`) while keeping math-font parens intact
        changed = True
        while changed and len(idx_run) >= 2:
            changed = False
            run_chars = [band_sorted[i].text for i in idx_run]
            if run_chars[-1] in _INLINE_CLOSE_DELIMS and not band_sorted[idx_run[-1]].is_math_font:
                if sum(1 for c in run_chars if c in _INLINE_CLOSE_DELIMS) > sum(1 for c in run_chars if c in _INLINE_OPEN_DELIMS):
                    idx_run.pop()
                    changed = True
                    continue
            if run_chars[0] in _INLINE_OPEN_DELIMS and not band_sorted[idx_run[0]].is_math_font:
                if sum(1 for c in run_chars if c in _INLINE_OPEN_DELIMS) > sum(1 for c in run_chars if c in _INLINE_CLOSE_DELIMS):
                    idx_run.pop(0)
                    changed = True

        run_glyphs = [band_sorted[i] for i in idx_run]
        if all(x.text in (",", ".", ";", ":", "(", ")", "[", "]") for x in run_glyphs):
            continue
        # Reject plain-font numeric-only runs (e.g. prose years or page numbers)
        if not any(x.is_math_font or x.text in _INLINE_REL_CHARS or x.text in _INLINE_OP_CHARS for x in run_glyphs):
            continue

        # Attach hovering off-band scripts (superscripts/subscripts) & radicals/big-ops spanning this run
        run_ids = {g.glyph_id for g in run_glyphs}
        run_x0 = min(rg.x0 for rg in run_glyphs)
        run_x1 = max(rg.x1 for rg in run_glyphs)
        for sg in col_offband_sym_cands:
            if sg.glyph_id in run_ids or sg.glyph_id in barriers:
                continue
            if (run_x0 - 2.0) <= sg.cx <= (run_x1 + 2.0):
                run_glyphs.append(sg)
                run_ids.add(sg.glyph_id)
        for sg in col_script_cands:
            if sg.glyph_id in run_ids or sg.glyph_id in barriers:
                continue
            if any(_is_valid_inline_script_attachment(sg, rg) for rg in list(run_glyphs)):
                run_glyphs.append(sg)
                run_ids.add(sg.glyph_id)

        run_vlines: list[VectorLine] = []
        adj_unattached_frac_bar: VectorLine | None = None
        if active_frac_bars and current_band_idx is not None:
            for vl, owner_b, frac_gs in active_frac_bars.values():
                if owner_b != current_band_idx:
                    continue
                if any((vl.x0 - 1.5) <= rg.cx <= (vl.x1 + 1.5) for rg in list(run_glyphs)) or any(
                    fg.glyph_id in run_ids for fg in frac_gs
                ):
                    run_vlines.append(vl)
                    for fg in frac_gs:
                        if (
                            fg.glyph_id not in run_ids
                            and fg.glyph_id not in barriers
                            and fg.glyph_id not in prose_barriers_global
                            and fg.glyph_id not in consumed_prior
                        ):
                            run_glyphs.append(fg)
                            run_ids.add(fg.glyph_id)
            run_x0_cur = min(rg.x0 for rg in run_glyphs)
            run_x1_cur = max(rg.x1 for rg in run_glyphs)
            adj_tol = max(7.0, 0.75 * band_fs)
            attached_line_ids = {v.line_id for v in run_vlines}
            for vl, owner_b, _ in active_frac_bars.values():
                if owner_b != current_band_idx or vl.line_id in attached_line_ids:
                    continue
                left_adj = (-1.5 <= (run_x0_cur - vl.x1) <= adj_tol) and not any(
                    bg.glyph_id in barriers and (vl.x1 - 1.0) <= bg.cx <= (run_x0_cur + 1.0)
                    for bg in band_sorted
                )
                right_adj = (-1.5 <= (vl.x0 - run_x1_cur) <= adj_tol) and not any(
                    bg.glyph_id in barriers and (run_x1_cur - 1.0) <= bg.cx <= (vl.x0 + 1.0)
                    for bg in band_sorted
                )
                if left_adj or right_adj:
                    adj_unattached_frac_bar = vl
                    break

        amb_hits = [ambiguous_nodes[i] for i in idx_run if i in ambiguous_nodes]
        for sg in col_offband_full_cands:
            if sg.glyph_id in run_ids or sg.glyph_id in barriers:
                continue
            if any(
                -0.2 * band_fs <= sg.x0 - rg.x1 <= 0.65 * band_fs
                or -0.2 * band_fs <= rg.x0 - sg.x1 <= 0.65 * band_fs
                for rg in list(run_glyphs)
            ):
                run_glyphs.append(sg)
                run_ids.add(sg.glyph_id)
                amb_hits.append((round(sg.baseline_y - band_base, 2), round(sg.font_size / max(1.0, band_fs), 2)))

        semantic_decs: list[ExtractionDecision] = []
        if (not run_vlines) and adj_unattached_frac_bar is None and (not amb_hits):
            lead_kept, lead_dec, lead_outcome = analyze_leading_annotation_marker(
                run_glyphs,
                band_sorted,
                band_fs,
                barriers,
                word_space=line_word_space,
                decision_prefix=f"p{page_number}_c{column_index}_reg{seq:03d}_lead",
            )
            if lead_dec is not None:
                semantic_decs.append(lead_dec)
                if lead_outcome == "exclude_leading_marker":
                    kept_lead_ids = {g.glyph_id for g in lead_kept}
                    run_glyphs = [g for g in run_glyphs if g.glyph_id in kept_lead_ids]
                    idx_run = [k for k in idx_run if band_sorted[k].glyph_id in kept_lead_ids]
        if not run_glyphs or not idx_run:
            continue

        right_tail_id = band_sorted[idx_run[-1]].glyph_id
        has_attached_offband_on_tail = any(
            g.glyph_id not in {band_sorted[k].glyph_id for k in idx_run}
            and g.x0 >= band_sorted[idx_run[-1]].x1 - 0.25 * band_fs
            for g in run_glyphs
        )
        if (not run_vlines) and adj_unattached_frac_bar is None and (not amb_hits) and (not has_attached_offband_on_tail):
            b_res = analyze_inline_right_boundary(idx_run, band_sorted, barriers, band_fs, line_word_space)
            if b_res.outcome == "exclude_external_unit":
                kept_ids = {band_sorted[k].glyph_id for k in b_res.trimmed_indices}
                # Keep attached offband scripts belonging to kept_ids
                run_glyphs = [
                    g for g in run_glyphs
                    if g.glyph_id in kept_ids or g.glyph_id != right_tail_id
                ]
                idx_run = list(b_res.trimmed_indices)
                semantic_decs.extend(b_res.decisions)
            elif b_res.outcome == "fail_closed":
                for k in b_res.expanded_indices:
                    eg = band_sorted[k]
                    if eg.glyph_id not in run_ids and eg.glyph_id not in consumed_prior:
                        run_glyphs.append(eg)
                        run_ids.add(eg.glyph_id)
                idx_run = list(b_res.expanded_indices)
                semantic_decs.extend(b_res.decisions)

        run_sorted = sorted(run_glyphs, key=lambda g: (g.x0, g.cy))
        bb = union_bboxes([g.bbox for g in run_sorted] + [vl.bbox for vl in run_vlines])

        pre_decs: list[ExtractionDecision] = []
        pre_decs.extend(semantic_decs)
        if amb_hits:
            pre_decs.append(
                ExtractionDecision(
                    decision_id=f"p{page_number}_c{column_index}_reg{seq:03d}_mfi",
                    candidate_type="mixed_font_inline",
                    outcome=DecisionOutcome.AMBIGUOUS.value,
                    source_glyph_ids=tuple(g.glyph_id for g in run_sorted),
                    source_bboxes=(bb,),
                    evidence={"baseline_delta": amb_hits[0][0], "font_ratio": amb_hits[0][1]},
                    confidence=0.20,
                    rejected_alternatives=("InlineMathRegion",),
                    validation_status="ambiguous_mixed_font_alignment",
                    uncertainty_reason="ambiguous_mixed_font_baseline_alignment",
                )
            )
        elif adj_unattached_frac_bar is not None:
            pre_decs.append(
                ExtractionDecision(
                    decision_id=f"p{page_number}_c{column_index}_reg{seq:03d}_mfi",
                    candidate_type="mixed_font_inline",
                    outcome=DecisionOutcome.AMBIGUOUS.value,
                    source_glyph_ids=tuple(g.glyph_id for g in run_sorted),
                    source_bboxes=(bb,),
                    evidence={
                        "adjacent_fraction_bar_id": adj_unattached_frac_bar.line_id,
                        "adjacent_fraction_bar_bbox": list(adj_unattached_frac_bar.bbox),
                    },
                    confidence=0.20,
                    rejected_alternatives=("InlineMathRegion",),
                    validation_status="adjacent_unattached_inline_fraction",
                    uncertainty_reason="adjacent_unattached_inline_fraction",
                )
            )
        elif len({g.font_name for g in run_sorted}) >= 2:
            pre_decs.append(
                ExtractionDecision(
                    decision_id=f"p{page_number}_c{column_index}_reg{seq:03d}_mfi",
                    candidate_type="mixed_font_inline",
                    outcome=DecisionOutcome.ACCEPTED.value,
                    source_glyph_ids=tuple(g.glyph_id for g in run_sorted),
                    source_bboxes=(bb,),
                    evidence={
                        "fonts": sorted({g.font_name for g in run_sorted}),
                        "source_text": "".join(g.text for g in run_sorted),
                    },
                    confidence=0.90,
                    constructed_node_type="InlineMathRegion",
                    validation_status="grouped_mixed_font",
                )
            )

        has_blocking_sem_dec = any(
            d.outcome in (DecisionOutcome.AMBIGUOUS.value, DecisionOutcome.UNSUPPORTED_STRUCTURE.value, DecisionOutcome.REJECTED.value)
            for d in pre_decs
        )
        split_groups: list[list[GlyphBox]] = [run_sorted]
        if (not run_vlines) and (not has_blocking_sem_dec):
            s_parts, s_dec = split_adjacent_same_line_expressions(
                run_sorted, body_sz, line_word_space=line_word_space
            )
            if s_dec is not None:
                pre_decs.append(s_dec)
            elif len(s_parts) > 1:
                split_groups = s_parts

        for part_idx, part_glyphs in enumerate(split_groups):
            part_bb = union_bboxes([g.bbox for g in part_glyphs] + [vl.bbox for vl in run_vlines])
            part_decs = list(pre_decs)
            if len(split_groups) > 1:
                part_decs.append(
                    ExtractionDecision(
                        decision_id=f"p{page_number}_c{column_index}_reg{seq:03d}_split",
                        candidate_type="semantic_boundary",
                        outcome=DecisionOutcome.ACCEPTED.value,
                        source_glyph_ids=tuple(g.glyph_id for g in part_glyphs),
                        source_bboxes=(part_bb,),
                        evidence={"split_part_index": part_idx, "split_part_count": len(split_groups)},
                        confidence=0.90,
                        constructed_node_type="InlineMathRegion",
                        validation_status="split_adjacent_expressions",
                    )
                )
            candidates.append(
                MathRegionCandidate(
                    region_id=f"p{page_number}_c{column_index}_reg{seq:03d}",
                    page_number=page_number,
                    column_index=column_index,
                    bbox=part_bb,
                    glyphs=tuple(part_glyphs),
                    vector_lines=tuple(sorted(run_vlines, key=lambda vl: (vl.y0, vl.x0))),
                    source_text="".join(g.text for g in part_glyphs),
                    is_inline=True,
                    block_id=part_glyphs[0].block_id,
                    pre_decisions=tuple(part_decs),
                    line_context_glyphs=_select_same_line_context_glyphs(part_glyphs, band_sorted, band_fs),
                )
            )
            consumed.update(g.glyph_id for g in part_glyphs)
            seq += 1

    c1_cands, c1_consumed = extract_publisher_italic_inline_candidates(
        band_sorted,
        all_column_glyphs,
        barriers=barriers,
        all_prose_barrier_ids=prose_barriers_global,
        consumed_ids=consumed_prior | consumed,
        band_fs=band_fs,
        line_word_space=line_word_space,
        page_number=page_number,
        column_index=column_index,
        start_seq=seq,
        is_owned_other_fn=_is_owned_by_other_band_or_fraction,
        select_line_context_fn=_select_same_line_context_glyphs,
        prior_band_trailing_hyphen=prior_band_trailing_hyphen,
        active_frac_bars=active_frac_bars,
        band_is_prose=band_is_prose,
        col_lines=col_lines,
    )
    candidates.extend(c1_cands)
    consumed.update(c1_consumed)
    return (candidates, consumed)


def _find_matching_delimiter_groups(
    glyphs: Sequence[GlyphBox],
    body_sz: float,
    *,
    guard_decisions_out: list[ExtractionDecision] | None = None,
    decision_prefix: str = "delim_grp",
) -> list[list[GlyphBox]]:
    """Detect math delimiter pairs whose interior spans multiple contiguous vertical rows."""
    pairs = {"[": "]", "(": ")", "{": "}", "|": "|", "‖": "‖"}
    opens = sorted((g for g in glyphs if g.text in pairs and g.is_math_font), key=lambda g: g.x0)
    closes = sorted((g for g in glyphs if g.text in pairs.values() and g.is_math_font), key=lambda g: g.x0)
    if not opens or not closes:
        return []

    by_cx = sorted(glyphs, key=lambda g: g.cx)
    cxs = [g.cx for g in by_cx]
    close_x0s = [c.x0 for c in closes]

    groups: list[list[GlyphBox]] = []
    used_close: set[str] = set()
    max_row_gap = max(8.0, 0.95 * body_sz)
    y_align_tol = max(3.5, 0.35 * body_sz)
    pairs_checked = 0

    for op in opens:
        if pairs_checked >= MAX_DELIMITER_PAIRS:
            if guard_decisions_out is not None:
                guard_decisions_out.append(
                    ExtractionDecision(
                        decision_id=f"{decision_prefix}_guard",
                        candidate_type="resource_guard",
                        outcome=DecisionOutcome.AMBIGUOUS.value,
                        source_glyph_ids=(op.glyph_id,),
                        source_bboxes=(op.bbox,),
                        evidence={"pairs_checked": pairs_checked, "max_delimiter_pairs": MAX_DELIMITER_PAIRS},
                        confidence=0.15,
                        rejected_alternatives=("MatrixNode",),
                        validation_status="complexity_guard",
                        uncertainty_reason="complexity_guard_exceeded_max_delimiter_pairs",
                    )
                )
            break

        target_close = pairs[op.text]
        start_ci = bisect_left(close_x0s, op.x1 - 0.1)
        candidates: list[GlyphBox] = []
        for cl in closes[start_ci:]:
            pairs_checked += 1
            if pairs_checked > MAX_DELIMITER_PAIRS:
                break
            if cl.glyph_id in used_close or cl.text != target_close:
                continue
            if abs(cl.baseline_y - op.baseline_y) <= y_align_tol or (cl.y0 <= op.y1 and cl.y1 >= op.y0):
                candidates.append(cl)
                break  # closes sorted by x0, first valid match is closest

        if pairs_checked > MAX_DELIMITER_PAIRS:
            if guard_decisions_out is not None:
                guard_decisions_out.append(
                    ExtractionDecision(
                        decision_id=f"{decision_prefix}_guard",
                        candidate_type="resource_guard",
                        outcome=DecisionOutcome.AMBIGUOUS.value,
                        source_glyph_ids=(op.glyph_id,),
                        source_bboxes=(op.bbox,),
                        evidence={"pairs_checked": pairs_checked, "max_delimiter_pairs": MAX_DELIMITER_PAIRS},
                        confidence=0.15,
                        rejected_alternatives=("MatrixNode",),
                        validation_status="complexity_guard",
                        uncertainty_reason="complexity_guard_exceeded_max_delimiter_pairs",
                    )
                )
            break
        if not candidates:
            continue
        cl = candidates[0]

        lo_i = bisect_left(cxs, op.x1 - 0.3)
        hi_i = bisect_right(cxs, cl.x0 + 0.3)
        y_min = min(op.y0, cl.y0) - 6.0 * body_sz
        y_max = max(op.y1, cl.y1) + 1.2 * body_sz
        span_box_glyphs = [
            g
            for g in by_cx[lo_i:hi_i]
            if g.glyph_id != op.glyph_id
            and g.glyph_id != cl.glyph_id
            and g.y0 >= y_min
            and g.y1 <= y_max
        ]
        if len(span_box_glyphs) < 2:
            continue
        # Walk contiguous vertical bands outward from the delimiter envelope, stopping at wide vertical gaps
        bands = _cluster_horizontal_bands(span_box_glyphs, body_sz)
        env_y0 = min(op.y0, cl.y0) - 0.8 * body_sz
        env_y1 = max(op.y1, cl.y1) + 0.8 * body_sz
        selected_bands = [b for b in bands if max(x.y1 for x in b) >= env_y0 and min(x.y0 for x in b) <= env_y1]
        if not selected_bands:
            continue
        first_idx = bands.index(selected_bands[0])
        last_idx = bands.index(selected_bands[-1])
        cur_top = min(x.y0 for x in bands[first_idx])
        for b_i in range(first_idx - 1, -1, -1):
            b_bot = max(x.y1 for x in bands[b_i])
            if (cur_top - b_bot) <= max_row_gap:
                selected_bands.insert(0, bands[b_i])
                cur_top = min(x.y0 for x in bands[b_i])
            else:
                break
        cur_bot = max(x.y1 for x in bands[last_idx])
        for b_i in range(last_idx + 1, len(bands)):
            b_top = min(x.y0 for x in bands[b_i])
            if (b_top - cur_bot) <= max_row_gap:
                selected_bands.append(bands[b_i])
                cur_bot = max(x.y1 for x in bands[b_i])
            else:
                break
        interior = [g for b in selected_bands for g in b]
        if len(interior) >= 2 and len(selected_bands) >= 2:
            y_span = max(g.y1 for g in interior) - min(g.y0 for g in interior)
            if y_span >= 1.45 * body_sz:
                used_close.add(cl.glyph_id)
                groups.append([op, cl, *interior])
    return groups


def _band_has_equation_tag(band: Sequence[GlyphBox], body_sz: float) -> bool:
    if len(band) < 3:
        return False
    sb = sorted(band, key=lambda g: g.x0)
    # Check trailing `(N)` separated from prior glyphs
    if sb[-1].text == ")" and sb[-3].text == "(" and sb[-2].text.isdigit():
        if len(sb) == 3 or (sb[-3].x0 - sb[-4].x1) >= 0.45 * body_sz:
            return True
    return False


def _band_top_relation_x(band: Sequence[GlyphBox]) -> float | None:
    rels = [g.cx for g in band if g.text in ("=", "≠", "≤", "≥", "≈", "≡", "<", ">")]
    return rels[0] if len(rels) == 1 else None


def detect_math_regions(norm_page: NormalizedPageGeometry) -> tuple[MathRegionCandidate, ...]:
    """Group normalized 2D glyphs and vector lines into isolated display & inline math regions."""
    meta = norm_page.metadata
    body_sz = meta.body_font_size
    gutter_x = meta.column_gutter_x

    # Partition glyphs & vector lines cleanly by column when a gutter exists
    col_buckets: dict[int, tuple[list[GlyphBox], list[VectorLine]]] = {}
    if gutter_x is None:
        col_buckets[0] = (list(norm_page.glyphs), list(norm_page.vector_lines))
    else:
        col_buckets[0] = ([], [])
        col_buckets[1] = ([], [])
        for g in norm_page.glyphs:
            col = 0 if g.cx <= gutter_x else 1
            col_buckets[col][0].append(g)
        for vl in norm_page.vector_lines:
            col = 0 if vl.cx <= gutter_x else 1
            col_buckets[col][1].append(vl)

    all_regions: list[MathRegionCandidate] = []
    for col_idx in sorted(col_buckets.keys()):
        col_glyphs, col_lines = col_buckets[col_idx]
        if not col_glyphs:
            continue

        bands = _cluster_horizontal_bands(col_glyphs, body_sz)
        band_id_of_glyph: dict[str, int] = {}
        band_baseline: dict[int, float] = {}
        band_fs_map: dict[int, float] = {}
        band_size_map: dict[int, int] = {}
        band_is_prose: dict[int, bool] = {}
        for bi, b in enumerate(bands):
            band_baseline[bi] = float(statistics.median(g.baseline_y for g in b))
            band_fs_map[bi] = float(statistics.median(g.font_size for g in b))
            band_size_map[bi] = len(b)
            band_is_prose[bi] = _is_prose_band(b, body_sz)
            for g in b:
                band_id_of_glyph[g.glyph_id] = bi

        # Precompute prose barriers for every band in this column so fraction expansion never steals prose letters
        barriers_by_band: dict[int, set[str]] = {
            bi: _identify_prose_barrier_ids(b, band_fs_map[bi]) for bi, b in enumerate(bands)
        }
        all_prose_barrier_ids: set[str] = {gid for bs in barriers_by_band.values() for gid in bs}

        # Precompute active horizontal fraction bars & their owner bands to isolate fraction glyphs
        frac_bars_col = [
            vl
            for vl in col_lines
            if vl.orientation == "horizontal"
            and vl.aspect_ratio >= 2.5
            and vl.width >= max(3.0, 0.30 * body_sz)
            and vl.effective_thickness <= max(3.5, 0.35 * body_sz)
        ]
        frac_owned_glyphs: dict[str, tuple[str, int, float]] = {}
        active_frac_bars: dict[str, tuple[VectorLine, int, tuple[GlyphBox, ...]]] = {}
        f_pad_x = max(1.0, 0.12 * body_sz)
        f_reach_y = max(12.0, 1.25 * body_sz)
        for vl in frac_bars_col:
            # Determine bar's owner horizontal line band (nearest prose/content band center/baseline)
            owner_b = min(
                band_baseline.keys(),
                key=lambda bi: abs(band_baseline[bi] - vl.cy),
            )
            above_g: list[GlyphBox] = []
            below_g: list[GlyphBox] = []
            for g in col_glyphs:
                if g.glyph_id in all_prose_barrier_ids:
                    continue
                g_band = band_id_of_glyph.get(g.glyph_id)
                if g_band is not None and g_band != owner_b:
                    gb_glyphs = bands[g_band]
                    gb_contained_under_bar = (
                        (not band_is_prose.get(g_band, False))
                        and min(x.x0 for x in gb_glyphs) >= vl.x0 - f_pad_x - 2.0
                        and max(x.x1 for x in gb_glyphs) <= vl.x1 + f_pad_x + 2.0
                    )
                    g_other_line = band_is_prose.get(g_band, False) or (
                        (not gb_contained_under_bar)
                        and band_size_map.get(g_band, 0) >= 3
                        and band_fs_map.get(g_band, 0.0) >= 0.78 * body_sz
                    )
                    if g_other_line and abs(g.baseline_y - band_baseline[g_band]) <= 0.45 * band_fs_map[g_band]:
                        continue
                ov = min(g.x1, vl.x1 + f_pad_x) - max(g.x0, vl.x0 - f_pad_x)
                if ov < 0.35 * max(1.0, g.width) and not ((vl.x0 - f_pad_x) <= g.cx <= (vl.x1 + f_pad_x)):
                    continue
                if 0.0 < (vl.cy - g.cy) <= f_reach_y:
                    blocked_by_bar = any(
                        ob.line_id != vl.line_id
                        and g.cy < ob.cy < vl.cy
                        and min(g.x1, ob.x1 + f_pad_x) > max(g.x0, ob.x0 - f_pad_x)
                        for ob in frac_bars_col
                    )
                    if not blocked_by_bar:
                        above_g.append(g)
                elif 0.0 < (g.cy - vl.cy) <= f_reach_y:
                    blocked_by_bar = any(
                        ob.line_id != vl.line_id
                        and vl.cy < ob.cy < g.cy
                        and min(g.x1, ob.x1 + f_pad_x) > max(g.x0, ob.x0 - f_pad_x)
                        for ob in frac_bars_col
                    )
                    if not blocked_by_bar:
                        below_g.append(g)
            if above_g and below_g:
                frac_gs = tuple(above_g + below_g)
                active_frac_bars[vl.line_id] = (vl, owner_b, frac_gs)
                for fg in frac_gs:
                    prev_own = frac_owned_glyphs.get(fg.glyph_id)
                    if prev_own is None or abs(fg.cy - vl.cy) < abs(fg.cy - prev_own[2]):
                        frac_owned_glyphs[fg.glyph_id] = (vl.line_id, owner_b, vl.cy)

        prose_glyph_ids: set[str] = set()
        inline_consumed_ids: set[str] = set()
        seq = 1

        for bi, band in enumerate(bands):
            if band_is_prose[bi]:
                for g in band:
                    prose_glyph_ids.add(g.glyph_id)
                prior_trailing_hyphen = False
                if bi > 0:
                    prev_nonspace = sorted(
                        (x for x in bands[bi - 1] if bool(x.text) and not x.text.isspace()),
                        key=lambda x: (x.x1, x.cy),
                    )
                    if prev_nonspace and prev_nonspace[-1].text in ("-", "\u2010", "\u00ad"):
                        if (band_baseline[bi] - band_baseline[bi - 1]) <= 2.2 * body_sz:
                            prior_trailing_hyphen = True
                inl_cands, inl_ids = _extract_inline_regions_from_band(
                    band,
                    col_glyphs,
                    body_sz,
                    col_idx,
                    meta.page_number,
                    seq,
                    inline_consumed_ids,
                    col_lines=col_lines,
                    current_band_idx=bi,
                    band_id_of_glyph=band_id_of_glyph,
                    band_baseline=band_baseline,
                    band_fs_map=band_fs_map,
                    band_size_map=band_size_map,
                    band_is_prose=band_is_prose,
                    frac_owned_glyphs=frac_owned_glyphs,
                    active_frac_bars=active_frac_bars,
                    all_prose_barrier_ids=all_prose_barrier_ids,
                    prior_band_trailing_hyphen=prior_trailing_hyphen,
                )
                all_regions.extend(inl_cands)
                inline_consumed_ids.update(inl_ids)
                seq += len(inl_cands)

        # Remaining non-prose glyphs are candidates for display math regions
        disp_glyphs = [
            g
            for g in col_glyphs
            if g.glyph_id not in prose_glyph_ids and g.glyph_id not in inline_consumed_ids
        ]
        if not disp_glyphs:
            continue

        # Phase 4 (P3): Conservative font-verified CMEX10 multi-piece & paired tall delimiter assembly
        assembled_disp, cmex_decs = assemble_cmex_delimiters(
            disp_glyphs,
            body_sz,
            decision_prefix=f"p{meta.page_number}_c{col_idx}_cmex",
        )
        disp_glyphs = list(assembled_disp)

        # Build adjacency Union-Find over display glyphs & vector lines (2D coordinate based)
        parent: dict[str, str] = {g.glyph_id: g.glyph_id for g in disp_glyphs}
        for vl in col_lines:
            parent[vl.line_id] = vl.line_id

        def find(k: str) -> str:
            while parent[k] != k:
                parent[k] = parent[parent[k]]
                k = parent[k]
            return k

        def union(a: str, b: str) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        # 1. Horizontal same-row proximity using spatial y-bucketing (avoids O(N^2) cross-row scans)
        horiz_link_gap = max(22.0, 2.2 * body_sz)
        y_bucket_step = max(6.0, 0.85 * body_sz)
        y_buckets: dict[int, list[GlyphBox]] = {}
        for g in disp_glyphs:
            y_buckets.setdefault(int(round(g.cy / y_bucket_step)), []).append(g)
        for yb, b_glyphs in y_buckets.items():
            # Neighbor buckets [-1, 0, +1] cover abs(cy_diff) <= 0.85 * body_sz safely
            local_glyphs: list[GlyphBox] = []
            for nb in (yb - 1, yb, yb + 1):
                if nb in y_buckets:
                    local_glyphs.extend(y_buckets[nb])
            local_sorted = sorted(local_glyphs, key=lambda g: (g.x0, g.cy))
            for idx, ga in enumerate(local_sorted):
                if int(round(ga.cy / y_bucket_step)) != yb:
                    continue
                for gb in local_sorted[idx + 1 :]:
                    if gb.x0 - ga.x1 > horiz_link_gap:
                        break
                    same_line = abs(ga.cy - gb.cy) <= 0.45 * body_sz
                    script_attach = (
                        min(ga.font_size, gb.font_size) <= 0.88 * body_sz
                        and abs(ga.cy - gb.cy) <= 0.85 * body_sz
                        and (gb.x0 - ga.x1) <= 0.70 * body_sz
                    )
                    if same_line or script_attach:
                        union(ga.glyph_id, gb.glyph_id)

        # 2. Fraction bar links (numerator above bar, denominator below bar, bar to adjacent `=`, `+`)
        horiz_bars = [
            vl
            for vl in col_lines
            if vl.orientation == "horizontal"
            and vl.aspect_ratio >= 2.5
            and vl.width >= 0.3 * body_sz
        ]
        bar_pad_x = max(2.0, 0.3 * body_sz)
        bar_reach_y = max(13.0, 1.22 * body_sz)
        bar_adj_x = max(14.0, 1.4 * body_sz)
        for vl in horiz_bars:
            b_lo = int(round((vl.cy - bar_reach_y) / y_bucket_step)) - 1
            b_hi = int(round((vl.cy + bar_reach_y) / y_bucket_step)) + 1
            for nb in range(b_lo, b_hi + 1):
                for g in y_buckets.get(nb, ()):
                    horiz_ov = min(g.x1, vl.x1 + bar_pad_x) - max(g.x0, vl.x0 - bar_pad_x)
                    g_band = band_id_of_glyph.get(g.glyph_id)
                    other_band_closer = False
                    if g_band is not None:
                        gb_glyphs = bands[g_band]
                        gb_under_bar = (
                            (not band_is_prose.get(g_band, False))
                            and min(x.x0 for x in gb_glyphs) >= vl.x0 - bar_pad_x - 2.0
                            and max(x.x1 for x in gb_glyphs) <= vl.x1 + bar_pad_x + 2.0
                        )
                        is_independent_other = band_is_prose.get(g_band, False) or (
                            (not gb_under_bar) and band_size_map.get(g_band, 0) >= 3
                        )
                        other_band_closer = (
                            is_independent_other
                            and abs(g.baseline_y - band_baseline[g_band]) < abs(g.cy - vl.cy)
                            and abs(band_baseline[g_band] - vl.cy) > 1.05 * body_sz
                        )
                    if other_band_closer:
                        continue
                    if horiz_ov >= 0.25 * max(1.0, g.width) and abs(g.cy - vl.cy) <= bar_reach_y:
                        union(vl.line_id, g.glyph_id)
                    elif (
                        abs(g.cy - vl.cy) <= 0.70 * body_sz
                        and (
                            (0.0 <= vl.x0 - g.x1 <= bar_adj_x)
                            or (0.0 <= g.x0 - vl.x1 <= bar_adj_x)
                        )
                    ):
                        union(vl.line_id, g.glyph_id)

        # 3. Enclosing matrix delimiters and row envelope links (spatially bounded)
        col_guard_decisions: list[ExtractionDecision] = list(cmex_decs)
        disp_y_sorted = sorted(disp_glyphs, key=lambda g: g.y0)
        disp_y0s = [g.y0 for g in disp_y_sorted]
        for m_group in _find_matching_delimiter_groups(
            disp_glyphs,
            body_sz,
            guard_decisions_out=col_guard_decisions,
            decision_prefix=f"p{meta.page_number}_c{col_idx}_dg",
        ):
            head_id = m_group[0].glyph_id
            g_bb = union_bboxes([g.bbox for g in m_group])
            for mg in m_group[1:]:
                union(head_id, mg.glyph_id)
            lo_y = bisect_left(disp_y0s, g_bb[1] - 2.0 * body_sz)
            hi_y = bisect_right(disp_y0s, g_bb[3] + 0.3 * body_sz)
            for g in disp_y_sorted[lo_y:hi_y]:
                if g.y1 >= g_bb[1] - 0.3 * body_sz and g.y0 <= g_bb[3] + 0.3 * body_sz:
                    if 0.0 <= g_bb[0] - g.x1 <= horiz_link_gap or 0.0 <= g.x0 - g_bb[2] <= horiz_link_gap:
                        union(head_id, g.glyph_id)

        # Link tall delimiters & rejected/incomplete CMEX pieces with horizontally adjacent vertically overlapping glyphs
        disp_ids_set = set(parent.keys())
        for gd in cmex_decs:
            valid_gids = [gid for gid in gd.source_glyph_ids if gid in disp_ids_set]
            for gid in valid_gids[1:]:
                union(valid_gids[0], gid)
        tall_or_cmex = [
            g
            for g in disp_glyphs
            if g.height >= 1.45 * body_sz or (g.source_text and any(ord(c) < 0x20 or 0xE000 <= ord(c) <= 0xF8FF for c in g.source_text))
        ]
        for tg in tall_or_cmex:
            lo_y = bisect_left(disp_y0s, tg.y0 - 0.3 * body_sz)
            hi_y = bisect_right(disp_y0s, tg.y1 + 0.3 * body_sz)
            for g in disp_y_sorted[lo_y:hi_y]:
                if g.y1 >= tg.y0 - 0.2 * body_sz and g.y0 <= tg.y1 + 0.2 * body_sz:
                    if 0.0 <= tg.x0 - g.x1 <= horiz_link_gap or 0.0 <= g.x0 - tg.x1 <= horiz_link_gap:
                        union(tg.glyph_id, g.glyph_id)

        # Collect connected components
        comp_glyphs: dict[str, list[GlyphBox]] = {}
        comp_lines: dict[str, list[VectorLine]] = {}
        for g in disp_glyphs:
            comp_glyphs.setdefault(find(g.glyph_id), []).append(g)
        for vl in col_lines:
            root = find(vl.line_id)
            if root in comp_glyphs:
                comp_lines.setdefault(root, []).append(vl)

        # 4. Controlled multi-line equation alignment merge (strict relation-alignment guard)
        raw_comps: list[tuple[list[GlyphBox], list[VectorLine]]] = [
            (comp_glyphs[r], comp_lines.get(r, [])) for r in comp_glyphs
        ]
        raw_comps.sort(key=lambda item: (min(g.y0 for g in item[0]), min(g.x0 for g in item[0])))

        merged_comps: list[tuple[list[GlyphBox], list[VectorLine]]] = []
        for g_list, l_list in raw_comps:
            if not merged_comps:
                merged_comps.append((list(g_list), list(l_list)))
                continue
            prev_g, prev_l = merged_comps[-1]
            # Only consider merging single-line components (not fractions/matrices) if both align on `=`
            prev_bands = _cluster_horizontal_bands(prev_g, body_sz)
            cur_bands = _cluster_horizontal_bands(g_list, body_sz)
            can_align_merge = False
            if len(cur_bands) == 1 and len(prev_bands) >= 1 and not l_list and not prev_l:
                prev_last = prev_bands[-1]
                cur_only = cur_bands[0]
                rel1 = _band_top_relation_x(prev_last)
                rel2 = _band_top_relation_x(cur_only)
                v_gap = min(g.y0 for g in cur_only) - max(g.y1 for g in prev_last)
                both_tagged = _band_has_equation_tag(prev_last, body_sz) and _band_has_equation_tag(cur_only, body_sz)
                # Ensure no prose band lies between them
                y_lo = max(g.y1 for g in prev_last)
                y_hi = min(g.y0 for g in cur_only)
                prose_between = any(
                    any(g.glyph_id in prose_glyph_ids for g in b)
                    for b in bands
                    if min(x.y0 for x in b) >= y_lo - 2.0 and max(x.y1 for x in b) <= y_hi + 2.0
                )
                if (
                    rel1 is not None
                    and rel2 is not None
                    and abs(rel1 - rel2) <= 0.85 * body_sz
                    and -2.0 <= v_gap <= 1.35 * body_sz
                    and not both_tagged
                    and not prose_between
                ):
                    can_align_merge = True
                elif (
                    rel1 is None
                    and rel2 is None
                    and not prose_between
                    and -2.0 <= v_gap <= 1.25 * body_sz
                ):
                    # Also keep delimiter-free aligned grid rows together (e.g. borderless 2x2 matrix)
                    from processors.math_extraction_poc.structures import _group_row_into_cells
                    c_prev = _group_row_into_cells(prev_last, body_sz)
                    c_cur = _group_row_into_cells(cur_only, body_sz)
                    if len(c_prev) >= 2 and len(c_prev) == len(c_cur):
                        aligned_cols = all(
                            min(max(x.x1 for x in ca), max(x.x1 for x in cb))
                            >= max(min(x.x0 for x in ca), min(x.x0 for x in cb)) - 0.35 * body_sz
                            for ca, cb in zip(c_prev, c_cur)
                        )
                        if aligned_cols:
                            can_align_merge = True

            if can_align_merge:
                prev_g.extend(g_list)
                prev_l.extend(l_list)
            else:
                merged_comps.append((list(g_list), list(l_list)))

        for g_list, l_list in merged_comps:
            g_sorted = sorted(g_list, key=lambda g: (g.cy, g.x0))
            emit_items: list[tuple[list[GlyphBox], tuple[ExtractionDecision, ...]]] = [(g_sorted, ())]
            if (not l_list) and len(_cluster_horizontal_bands(g_sorted, body_sz)) == 1:
                g_trimmed, _ = trim_boundary_punctuation(g_sorted, body_sz, is_inline=False)
                if not g_trimmed:
                    continue
                lead_kept, lead_dec, lead_outcome = analyze_leading_annotation_marker(
                    g_trimmed,
                    g_sorted,
                    body_sz,
                    set(),
                    word_space=None,
                    decision_prefix=f"p{meta.page_number}_c{col_idx}_disp_lead",
                )
                extra_lead_decs: tuple[ExtractionDecision, ...] = (lead_dec,) if lead_dec is not None else ()
                if lead_outcome == "exclude_leading_marker":
                    g_trimmed = lead_kept
                if not g_trimmed:
                    continue
                if all(x.text in (",", ".", ";", ":", "(", ")", "[", "]", "{", "}") for x in g_trimmed):
                    continue
                s_parts, s_dec = split_adjacent_same_line_expressions(g_trimmed, body_sz, line_word_space=None)
                if s_dec is not None:
                    emit_items = [(g_trimmed, extra_lead_decs + (s_dec,))]
                elif len(s_parts) > 1:
                    emit_items = [
                        (
                            part,
                            extra_lead_decs + (
                                ExtractionDecision(
                                    decision_id=f"p{meta.page_number}_c{col_idx}_split_{pi}",
                                    candidate_type="semantic_boundary",
                                    outcome=DecisionOutcome.ACCEPTED.value,
                                    source_glyph_ids=tuple(pg.glyph_id for pg in part),
                                    source_bboxes=(union_bboxes([pg.bbox for pg in part]),),
                                    evidence={"split_part_index": pi, "split_part_count": len(s_parts)},
                                    confidence=0.90,
                                    constructed_node_type="DisplayMathRegion",
                                    validation_status="split_adjacent_expressions",
                                ),
                            ),
                        )
                        for pi, part in enumerate(s_parts)
                    ]
                else:
                    emit_items = [(g_trimmed, extra_lead_decs)]

            for item_glyphs, sem_guards in emit_items:
                bb = union_bboxes([g.bbox for g in item_glyphs] + [vl.bbox for vl in l_list])
                matching_guards = tuple(
                    gd
                    for gd in col_guard_decisions
                    if (
                        gd.candidate_type == "cmex_delimiter"
                        and gd.source_bboxes
                        and any(
                            not (b[2] < bb[0] - 2.0 or b[0] > bb[2] + 2.0 or b[3] < bb[1] - 2.0 or b[1] > bb[3] + 2.0)
                            for b in gd.source_bboxes
                        )
                    )
                    or (
                        gd.candidate_type == "resource_guard"
                        and (
                            not (gd.source_bboxes and (gd.source_bboxes[0][2] < bb[0] - 20.0 or gd.source_bboxes[0][0] > bb[2] + 20.0))
                            or len(item_glyphs) > 25
                        )
                    )
                )
                disp_line_ctx = (
                    _select_same_line_context_glyphs(item_glyphs, col_glyphs, body_sz)
                    if (not l_list) and len(_cluster_horizontal_bands(item_glyphs, body_sz)) == 1
                    else ()
                )
                all_regions.append(
                    MathRegionCandidate(
                        region_id=f"p{meta.page_number}_c{col_idx}_reg{seq:03d}",
                        page_number=meta.page_number,
                        column_index=col_idx,
                        bbox=bb,
                        glyphs=tuple(item_glyphs),
                        vector_lines=tuple(sorted(l_list, key=lambda vl: (vl.y0, vl.x0))),
                        source_text="".join(g.text for g in sorted(item_glyphs, key=lambda g: (round(g.y0 / 4.0), g.x0))),
                        is_inline=False,
                        block_id=item_glyphs[0].block_id,
                        pre_decisions=tuple(matching_guards) + sem_guards,
                        line_context_glyphs=disp_line_ctx,
                    )
                )
                seq += 1

    y_bucket_h = max(4.0, 0.45 * body_sz)
    by_col: dict[int, list[MathRegionCandidate]] = {}
    for reg in all_regions:
        by_col.setdefault(reg.column_index, []).append(reg)

    sorted_regions: list[MathRegionCandidate] = []
    for col_idx in sorted(by_col.keys()):
        col_regs = sorted(
            by_col[col_idx],
            key=lambda r: (0.5 * (r.bbox[1] + r.bbox[3]), r.bbox[0], r.bbox[1]),
        )
        bands: list[list[MathRegionCandidate]] = []
        band_anchor_cy = 0.0
        for reg in col_regs:
            cy = 0.5 * (reg.bbox[1] + reg.bbox[3])
            if not bands or abs(cy - band_anchor_cy) > y_bucket_h:
                bands.append([reg])
                band_anchor_cy = cy
            else:
                bands[-1].append(reg)
        for band in bands:
            band.sort(key=lambda r: (r.bbox[0], r.bbox[1]))
            sorted_regions.extend(band)
    return tuple(sorted_regions)
