"""Mathematical content detection and two-tier preservation for PDFs."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf as fitz  # PyMuPDF

from engine.ir import MathStatus, set_math_status
from processors.publisher_italic_guard import (
    C1SeededTerm,
    SCRIPT_SIZE_RATIO_MAX,
    analyze_line_publisher_italic_c1,
    has_font_name_italic_evidence,
)
from processors.signed_exponent_guard import (
    C5A_SIGN_CHARS,
    ProductionC5aGuardResult,
    evaluate_production_1d_nodes_c5a,
    evaluate_production_spans_c5a,
)


class _C5aGuardIntercepted(Exception):
    """Internal control-flow signal raised when any 1D math leaf fails closed under C5a."""

    def __init__(self, result: ProductionC5aGuardResult) -> None:
        super().__init__(result.reason or "c5a_intercepted")
        self.result = result


def _with_c5a_ctx_kind(c5a_ctx: dict[str, Any] | None, kind: str) -> dict[str, Any] | None:
    if c5a_ctx is None:
        return None
    nxt = dict(c5a_ctx)
    nxt["structural_context_kind"] = kind
    return nxt

logger = logging.getLogger(__name__)


# Font family tokens strongly indicative of mathematical typesetting
_MATH_FONT_RE = re.compile(
    r"(?:CMMI|CMSY|CMEX|MSAM|MSBM|EUFM|EUSM|CMMIB|CMBSY|LMMath|LatinModernMath|"
    r"Cambria\s*Math|STIX|TeXGyre.*Math|DejaVuMath|Asana-?Math|XITS-?Math|"
    r"LibertinusMath|NewTXMath|FiraMath|MathJax|MT-?Extra|Mathematica|"
    r"MathematicalPi|UniversalMath|Euclid\s*(?:Symbol|Math|Extra)|^Symbol$)",
    re.IGNORECASE,
)

# Extension/large-operator fonts whose plain text extraction loses 2D geometry
_LARGE_OP_FONT_RE = re.compile(
    r"(?:CMEX|LMMathExtension|STIXSize|MathExtension|MT-?Extra|Euclid\s*Extra)",
    re.IGNORECASE,
)

# Trailing equation number such as (1), (1.1), (A.2), [3.4]
_EQ_NUMBER_RE = re.compile(r"(?:\(\s*[A-Za-z]?\d+(?:\.\d+)*[a-z]?\s*\)|\[\s*\d+(?:\.\d+)*\s*\])\s*$")

# ASCII/Unicode math operators
_MATH_OPERATORS = set("=+-×÷±∓≤≥≠≈≡≅∝∑∏∫∬∭∮∂∇√∞∈∉∋⊂⊃⊆⊇∪∩∧∨¬⇒⇔→←↔∀∃⊥∥∠°′″⋅·∗∘⊗⊕")

# Inline math expression heuristic for prose spans
_INLINE_EXPR_RE = re.compile(
    r"(?:[A-Za-zα-ωΑ-Ω]\s*[=<>≤≥≠≈∈∉⊂⊆→]\s*[^\s,;]{1,30}|"
    r"[∑∏∫∂∇√∞∀∃][^\s,;]{0,20}|"
    r"\b[A-Za-z]\([A-Za-z0-9,\s\+\-\*\/]{1,18}\)\s*[=<>≤≥])"
)


@dataclass
class MathAnalysis:
    """Result of math heuristic analysis for a PDF text block."""

    is_equation_block: bool = False
    has_inline_math: bool = False
    math_mode: str = "none"  # "none" | "inline" | "display" | "image_fallback"
    confidence: float = 0.0
    reasons: list[str] = field(default_factory=list)
    equation_number: str | None = None
    inline_math_spans: list[str] = field(default_factory=list)


def _is_math_unicode_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x0370 <= code <= 0x03FF  # Greek and Coptic
        or 0x2070 <= code <= 0x209F  # Superscripts and Subscripts
        or 0x2190 <= code <= 0x21FF  # Arrows
        or 0x2200 <= code <= 0x22FF  # Mathematical Operators
        or 0x27C0 <= code <= 0x27EF  # Misc Math Symbols-A
        or 0x2980 <= code <= 0x29FF  # Misc Math Symbols-B
        or 0x2A00 <= code <= 0x2AFF  # Supplemental Math Operators
        or 0x1D400 <= code <= 0x1D7FF  # Mathematical Alphanumeric Symbols
    )


def _is_garbled_or_pua(ch: str) -> bool:
    code = ord(ch)
    if code == 0xFFFD:  # Unicode replacement char
        return True
    if 0xE000 <= code <= 0xF8FF:  # Private Use Area (broken ToUnicode CMap)
        return True
    if code < 0x20 and ch not in ("\n", "\r", "\t"):
        return True
    return False


def filter_fraction_bar_drawings(page_drawings: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Pre-filter page drawings down to thin horizontal candidate fraction bars once per page."""
    if not page_drawings:
        return []
    out: list[dict[str, Any]] = []
    for d in page_drawings:
        rect = d.get("rect")
        if rect is None:
            continue
        rw = float(rect.x1) - float(rect.x0)
        rh = float(rect.y1) - float(rect.y0)
        if rh <= 2.2 and rw >= 3.5:
            out.append(d)
    return out


def _has_fraction_bar_drawing(
    bbox: list[float],
    page_drawings: list[dict[str, Any]] | None,
) -> bool:
    """Check if vector drawings inside an equation bbox contain horizontal fraction bars."""
    if not page_drawings:
        return False
    bx0, by0, bx1, by1 = bbox
    bw = max(1.0, bx1 - bx0)
    bh = max(1.0, by1 - by0)
    for d in page_drawings:
        rect = d.get("rect")
        if rect is None:
            continue
        rx0, ry0, rx1, ry1 = float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)
        # Must lie inside the equation bbox
        if rx0 < bx0 - 2 or rx1 > bx1 + 2 or ry0 < by0 - 2 or ry1 > by1 + 2:
            continue
        rw = rx1 - rx0
        rh = ry1 - ry0
        # Horizontal thin bar not spanning the entire page/block top or bottom border
        if rh <= 2.2 and 6.0 <= rw <= bw * 0.92:
            rel_y = (ry0 - by0) / bh
            if 0.15 <= rel_y <= 0.85:
                return True
    return False


def _detect_sub_superscript_layout(lines: list[dict[str, Any]]) -> bool:
    """Detect sub/superscripts or stacked limits via script size drop or baseline offset.

    Plain-text extraction flattens `θ_{t+1}` -> `θt+1`, `x^n` -> `xn`, and
    `lim_{x→a}` -> `lim x→a`, which produces mathematically wrong formulas.
    Detecting smaller script spans or vertical baseline offsets on math spans
    ensures these are preserved as high-DPI source crops (`image_fallback`).
    """
    spans_info: list[tuple[float, float, float, float, float, str, str]] = []
    for ln in lines:
        for sp in ln.get("spans", []):
            txt = str(sp.get("text", "")).strip()
            if not txt:
                continue
            sz = float(sp.get("size", 0.0) or 0.0)
            sb = sp.get("bbox")
            if not sb or len(sb) != 4 or sz <= 0:
                continue
            origin = sp.get("origin")
            orig_y = float(origin[1]) if (origin and len(origin) >= 2) else float(sb[3])
            font_name = str(sp.get("font", ""))
            spans_info.append((sz, orig_y, float(sb[0]), float(sb[2]), float(sb[1]), font_name, txt))

    if len(spans_info) < 2:
        return False

    max_sz = max(s[0] for s in spans_info)
    if max_sz <= 0:
        return False

    # 1. Smaller script-sized math span (classic sub/superscript or limit bound, ~0.55x-0.88x main size)
    for sz, orig_y, x0, x1, y0, font_name, txt in spans_info:
        if sz <= max_sz * 0.88:
            is_math = bool(_MATH_FONT_RE.search(font_name)) or any(
                _is_math_unicode_char(c) or c in _MATH_OPERATORS for c in txt
            )
            if is_math or len(txt) <= 8:
                return True

    # 2. Significant baseline offset between horizontally adjacent/overlapping math spans
    for i in range(len(spans_info)):
        sz_a, oy_a, ax0, ax1, _, fn_a, txt_a = spans_info[i]
        for j in range(i + 1, len(spans_info)):
            sz_b, oy_b, bx0, bx1, _, fn_b, txt_b = spans_info[j]
            dy = abs(oy_a - oy_b)
            # Sub/superscript or limit offset is typically 1.3pt..0.95*max_sz
            if 1.3 <= dy <= max_sz * 0.95:
                # Horizontally adjacent (within 18pt) or overlapping (stacked limit under lim/sum)
                h_gap = max(bx0 - ax1, ax0 - bx1)
                if h_gap <= 18.0:
                    if _MATH_FONT_RE.search(fn_a) or _MATH_FONT_RE.search(fn_b):
                        return True
    return False


def cell_has_complex_math(
    page: fitz.Page,
    cell_bbox: list[float],
) -> tuple[bool, list[float] | None]:
    """Check whether a PDF table cell contains mathematical expressions needing a 300 DPI crop.

    Returns `(True, tight_spans_bbox)` when the cell contains math-font formulas with
    sub/superscripts, primes, fractions, or predominantly math-font notation, else `(False, None)`.
    """
    if not cell_bbox or len(cell_bbox) != 4:
        return False, None
    clip = fitz.Rect(float(cell_bbox[0]), float(cell_bbox[1]), float(cell_bbox[2]), float(cell_bbox[3]))
    if clip.width <= 2.0 or clip.height <= 2.0:
        return False, None

    try:
        pdict = page.get_text("dict", clip=clip)
    except Exception:
        return False, None

    all_lines: list[dict[str, Any]] = []
    total_chars = 0
    math_font_chars = 0
    math_unicode_chars = 0
    min_x, min_y = float("inf"), float("inf")
    max_x, max_y = float("-inf"), float("-inf")

    for blk in pdict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            all_lines.append(ln)
            for sp in ln.get("spans", []):
                txt = str(sp.get("text", "")).strip()
                if not txt:
                    continue
                sb = sp.get("bbox")
                if sb and len(sb) == 4:
                    min_x = min(min_x, float(sb[0]))
                    min_y = min(min_y, float(sb[1]))
                    max_x = max(max_x, float(sb[2]))
                    max_y = max(max_y, float(sb[3]))
                is_mf = bool(_MATH_FONT_RE.search(str(sp.get("font", ""))))
                for ch in txt:
                    if ch.isspace():
                        continue
                    total_chars += 1
                    if is_mf:
                        math_font_chars += 1
                    if _is_math_unicode_char(ch) or ch in _MATH_OPERATORS:
                        math_unicode_chars += 1

    if total_chars == 0 or min_x >= max_x or min_y >= max_y:
        return False, None

    math_ratio = math_font_chars / total_chars
    has_sub_sup = _detect_sub_superscript_layout(all_lines)
    if has_sub_sup and (math_font_chars > 0 or math_unicode_chars > 0):
        return True, [min_x, min_y, max_x, max_y]
    # Pure mathematical formula cells (e.g. f(x)g(x), f(g(x)) in DejaVuMath / CMMI)
    if math_ratio >= 0.70 and total_chars >= 2:
        return True, [min_x, min_y, max_x, max_y]
    return False, None


def _detect_2d_vertical_stacking(lines: list[dict[str, Any]], body_font_size: float) -> bool:
    """Detect stacked fractions, limits, or matrices via overlapping x-spans at distinct y-baselines."""
    spans_geom: list[tuple[float, float, float, float, str]] = []
    for line in lines:
        for span in line.get("spans", []):
            txt = str(span.get("text", "")).strip()
            if not txt:
                continue
            sb = span.get("bbox")
            if not sb or len(sb) != 4:
                continue
            spans_geom.append((float(sb[0]), float(sb[1]), float(sb[2]), float(sb[3]), txt))

    if len(spans_geom) < 3:
        return False

    # Count pairs of spans with substantial horizontal overlap and distinct vertical positions
    # (classic numerator over denominator, or upper/lower limits on sum/integral)
    stacked_pairs = 0
    for i in range(len(spans_geom)):
        ax0, ay0, ax1, ay1, atxt = spans_geom[i]
        ac_y = (ay0 + ay1) / 2.0
        for j in range(i + 1, len(spans_geom)):
            bx0, by0, bx1, by1, btxt = spans_geom[j]
            bc_y = (by0 + by1) / 2.0
            dy = abs(ac_y - bc_y)
            if dy < body_font_size * 0.45 or dy > body_font_size * 2.8:
                continue
            x_overlap = min(ax1, bx1) - max(ax0, bx0)
            min_w = max(1.0, min(ax1 - ax0, bx1 - bx0))
            if x_overlap > 0 and (x_overlap / min_w) >= 0.45:
                # Ignore full prose lines stacking naturally; check narrow mathematical tokens
                if (ax1 - ax0) < 160.0 and (bx1 - bx0) < 160.0:
                    stacked_pairs += 1
                    if stacked_pairs >= 2:
                        return True
    return False


def analyze_text_block_math(
    block_dict: dict[str, Any],
    page_width: float = 612.0,
    body_font_size: float = 10.0,
    page_drawings: list[dict[str, Any]] | None = None,
) -> MathAnalysis:
    """Analyze a PyMuPDF text block dict to detect display/inline math and reliability tier."""
    lines = block_dict.get("lines", [])
    if not lines:
        return MathAnalysis()

    bbox = [float(v) for v in block_dict.get("bbox", [0.0, 0.0, 0.0, 0.0])]
    total_nonspace = 0
    math_font_chars = 0
    large_op_font_hits = 0
    math_unicode_chars = 0
    operator_chars = 0
    garbled_chars = 0
    alpha_word_count = 0
    single_char_spans = 0
    total_spans = 0

    line_texts: list[str] = []
    inline_spans: list[str] = []

    for line in lines:
        parts: list[str] = []
        for span in line.get("spans", []):
            raw_text = str(span.get("text", ""))
            stripped = raw_text.strip()
            if not stripped:
                parts.append(raw_text)
                continue
            total_spans += 1
            if len(stripped) <= 2:
                single_char_spans += 1

            font_name = str(span.get("font", ""))
            is_math_font = bool(_MATH_FONT_RE.search(font_name))
            is_large_op = bool(_LARGE_OP_FONT_RE.search(font_name))
            if is_large_op:
                large_op_font_hits += 1

            span_has_math = is_math_font
            for ch in raw_text:
                if ch.isspace():
                    continue
                total_nonspace += 1
                if is_math_font:
                    math_font_chars += 1
                if _is_math_unicode_char(ch):
                    math_unicode_chars += 1
                    span_has_math = True
                if ch in _MATH_OPERATORS:
                    operator_chars += 1
                if _is_garbled_or_pua(ch):
                    garbled_chars += 1

            if span_has_math and len(stripped) <= 60:
                inline_spans.append(stripped)
            parts.append(raw_text)

        joined_line = "".join(parts).strip()
        if joined_line:
            line_texts.append(joined_line)

    full_text = "\n".join(line_texts).strip()
    if total_nonspace == 0 or not full_text:
        return MathAnalysis()

    # Count genuine natural-language English words (length >= 3, purely ASCII letters)
    prose_words = re.findall(r"\b[A-Za-z]{3,}\b", full_text)
    alpha_word_count = len(prose_words)

    math_font_ratio = math_font_chars / total_nonspace
    math_unicode_ratio = math_unicode_chars / total_nonspace
    operator_ratio = operator_chars / total_nonspace
    combined_math_ratio = (math_font_chars + math_unicode_chars + operator_chars) / total_nonspace

    eq_num_match = _EQ_NUMBER_RE.search(full_text)
    equation_number = eq_num_match.group(0).strip() if eq_num_match else None
    # Avoid misclassifying publication years like "(2024)" or "(1998)" as equation numbers
    if equation_number and re.fullmatch(r"\(\s*(?:19|20)\d{2}\s*\)", equation_number):
        equation_number = None

    has_strong_relation = bool(re.search(r"[=≤≥≠≈≡⇒⇔→∑∏∫∂∇√]", full_text))
    is_indented_or_centered = bbox[0] > page_width * 0.14
    short_block = total_nonspace <= 220 and alpha_word_count <= 14

    reasons: list[str] = []
    score = 0.0

    if math_font_ratio >= 0.35:
        score += 0.45
        reasons.append(f"math_font_ratio={math_font_ratio:.2f}")
    elif math_font_ratio >= 0.15:
        score += 0.22
        reasons.append(f"math_font_ratio={math_font_ratio:.2f}")

    if math_unicode_ratio >= 0.15:
        score += 0.35
        reasons.append(f"math_unicode_ratio={math_unicode_ratio:.2f}")
    elif math_unicode_chars >= 2:
        score += 0.15
        reasons.append(f"math_unicode_chars={math_unicode_chars}")

    if operator_ratio >= 0.12 and has_strong_relation:
        score += 0.30
        reasons.append(f"operator_ratio={operator_ratio:.2f}")
    elif has_strong_relation and short_block:
        score += 0.18
        reasons.append("relation_operator_in_short_block")

    if equation_number and (has_strong_relation or math_font_chars > 0 or math_unicode_chars > 0):
        score += 0.35
        reasons.append(f"equation_number={equation_number}")

    if large_op_font_hits > 0:
        score += 0.40
        reasons.append(f"large_op_font_hits={large_op_font_hits}")

    if is_indented_or_centered and short_block and (has_strong_relation or math_font_ratio >= 0.20):
        score += 0.15
        reasons.append("indented_or_centered_formula")

    # Guardrail against classifying regular prose paragraphs (even technical ones) as display equations
    prose_word_cnt = _count_prose_words(full_text)
    is_prose_heavy = (
        (prose_word_cnt >= 15 and math_font_ratio < 0.45 and combined_math_ratio < 0.40)
        or (bbox[0] <= page_width * 0.14 and prose_word_cnt >= 5)
        or (prose_word_cnt >= 3 and math_font_ratio < 0.30 and not has_strong_relation and large_op_font_hits == 0)
    )
    # Also guard against citation/reference lines or plain numbered list items without math fonts/relations
    is_equation_block = (not is_prose_heavy) and score >= 0.55 and (
        has_strong_relation or math_font_ratio >= 0.35 or large_op_font_hits > 0 or math_unicode_ratio >= 0.25
    )

    if is_equation_block:
        # Decide Tier 1 ("display" verbatim) vs Tier 2 ("image_fallback" 300 DPI crop)
        fallback_reasons: list[str] = []
        if garbled_chars > 0:
            fallback_reasons.append(f"garbled_or_pua_chars={garbled_chars}")
        if large_op_font_hits > 0:
            fallback_reasons.append("large_operator_extension_font")
        if _has_fraction_bar_drawing(bbox, page_drawings):
            fallback_reasons.append("fraction_bar_vector_drawing")
        if _detect_2d_vertical_stacking(lines, body_font_size):
            fallback_reasons.append("2d_vertical_stacking_detected")
        if _detect_sub_superscript_layout(lines):
            fallback_reasons.append("sub_or_superscript_baseline_variation")
        if len(line_texts) >= 3 and (single_char_spans / max(1, total_spans)) >= 0.45:
            fallback_reasons.append("fragmented_multiline_math_spans")
        # Legacy Type1 TeX fonts (CMMI/CMSY) frequently remap symbols like '-', '≤', '∈', '→'
        # to non-Unicode ASCII/control codepoints when extracted as plain text.
        if math_font_chars >= 4 and any(
            re.search(r"(?:CMMI|CMSY|CMEX|MSAM|MSBM|Symbol)", str(sp.get("font", "")), re.IGNORECASE)
            for ln in lines
            for sp in ln.get("spans", [])
        ):
            # Check if extracted text actually has suspicious non-standard symbol mappings or multiple lines
            if len(line_texts) >= 2 or single_char_spans >= 4 or any(ord(c) > 0x7E and not _is_math_unicode_char(c) for c in full_text):
                fallback_reasons.append("legacy_tex_or_symbol_font_structure")

        if fallback_reasons:
            return MathAnalysis(
                is_equation_block=True,
                has_inline_math=False,
                math_mode="image_fallback",
                confidence=min(1.0, score),
                reasons=reasons + fallback_reasons,
                equation_number=equation_number,
                inline_math_spans=[],
            )
        return MathAnalysis(
            is_equation_block=True,
            has_inline_math=False,
            math_mode="display",
            confidence=min(1.0, score),
            reasons=reasons,
            equation_number=equation_number,
            inline_math_spans=[],
        )

    # Not a display equation: check if prose block contains inline math expressions
    for m in _INLINE_EXPR_RE.finditer(full_text):
        expr = m.group(0).strip()
        if expr and expr not in inline_spans:
            inline_spans.append(expr)

    # Deduplicate inline spans preserving order
    dedup_inline: list[str] = []
    seen_inline: set[str] = set()
    for sp in inline_spans:
        if sp not in seen_inline:
            seen_inline.add(sp)
            dedup_inline.append(sp)

    has_inline = bool(
        dedup_inline
        and (math_font_chars >= 2 or math_unicode_chars >= 2 or bool(_INLINE_EXPR_RE.search(full_text)))
    )
    if has_inline:
        return MathAnalysis(
            is_equation_block=False,
            has_inline_math=True,
            math_mode="inline",
            confidence=min(1.0, max(0.35, score)),
            reasons=reasons or ["inline_math_detected"],
            equation_number=None,
            inline_math_spans=dedup_inline[:25],
        )

    return MathAnalysis()


_MATH_FUNC_WORDS: frozenset[str] = frozenset(
    {
        "sin", "cos", "tan", "sec", "csc", "cot", "exp", "log", "ln", "lim",
        "max", "min", "arg", "sup", "inf", "det", "dim", "ker", "mod",
        "sum", "diag", "sgn", "sign", "rank", "trace", "tr", "softmax", "relu",
    }
)


def _count_prose_words(text: str) -> int:
    """Count genuine English prose words (length >= 3, excluding math function names)."""
    return sum(1 for w in re.findall(r"\b[A-Za-z]{3,}\b", text or "") if w.lower() not in _MATH_FUNC_WORDS)


def _line_text_and_math_stats(line: dict[str, Any]) -> tuple[str, int, float, list[float]]:
    """Return `(text, prose_word_count, math_char_ratio, bbox)` for a PyMuPDF line dict."""
    parts: list[str] = []
    total_ch = 0
    math_ch = 0
    for sp in line.get("spans", []):
        st = str(sp.get("text", ""))
        parts.append(st)
        fn = str(sp.get("font", ""))
        is_mf = bool(_MATH_FONT_RE.search(fn))
        for ch in st:
            if ch.isspace():
                continue
            total_ch += 1
            if is_mf or _is_math_unicode_char(ch) or ch in _MATH_OPERATORS:
                math_ch += 1
    txt = "".join(parts).strip()
    lb = [float(v) for v in line.get("bbox", [0.0, 0.0, 0.0, 0.0])]
    return txt, _count_prose_words(txt), (math_ch / max(1, total_ch)), lb


_REBUILD_MONO_FONT_RE = re.compile(
    r"(?:Courier|Consolas|Monaco|Menlo|DejaVuSansMono|LiberationMono|"
    r"Inconsolata|CMTT|LMMono|SourceCodePro|FiraCode|UbuntuMono|JetBrainsMono|Mono)",
    re.IGNORECASE,
)
_REBUILD_LIST_LINE_RE = re.compile(
    r"^\s*(?:[•●▪◦\-–—*]|\d{1,3}[.)]|\([A-Za-z0-9]{1,3}\)|[A-Za-z][.)]|[ivxlcdmIVXLCDM]{1,5}[.)])\s+"
)


def _rebuild_text_item_from_lines(
    template: dict[str, Any],
    lines: list[dict[str, Any]],
    body_font_size: float,
) -> dict[str, Any] | None:
    """Construct a canonical `raw_text_item` dict from a subset/union of PyMuPDF line dicts."""
    valid_lines = [ln for ln in lines if any(str(sp.get("text", "")).strip() for sp in ln.get("spans", []))]
    if not valid_lines:
        return None
    x0 = min(float(ln["bbox"][0]) for ln in valid_lines)
    y0 = min(float(ln["bbox"][1]) for ln in valid_lines)
    x1 = max(float(ln["bbox"][2]) for ln in valid_lines)
    y1 = max(float(ln["bbox"][3]) for ln in valid_lines)

    raw_lines_text: list[str] = []
    total_chars = 0
    bold_chars = 0
    italic_chars = 0
    mono_chars = 0
    weighted_sz = 0.0
    for ln in valid_lines:
        parts: list[str] = []
        for sp in ln.get("spans", []):
            st = str(sp.get("text", ""))
            parts.append(st)
            n_ch = len(st.strip())
            if n_ch <= 0:
                continue
            total_chars += n_ch
            sz = float(sp.get("size", body_font_size) or body_font_size)
            weighted_sz += sz * n_ch
            flags = int(sp.get("flags", 0) or 0)
            raw_fn = str(sp.get("font", ""))
            fn = raw_fn.lower()
            if (flags & 16) or ("bold" in fn) or ("black" in fn):
                bold_chars += n_ch
            if (flags & 2) or ("italic" in fn) or ("oblique" in fn):
                italic_chars += n_ch
            if _REBUILD_MONO_FONT_RE.search(raw_fn):
                mono_chars += n_ch
        lt = "".join(parts).strip()
        if lt:
            raw_lines_text.append(lt)
    if total_chars == 0 or not raw_lines_text:
        return None

    is_mono = (mono_chars / total_chars) >= 0.70
    list_line_count = sum(1 for lt in raw_lines_text if _REBUILD_LIST_LINE_RE.match(lt))
    preserve_nl = is_mono or (len(raw_lines_text) > 1 and list_line_count >= 2)

    if preserve_nl:
        if is_mono:
            text = "\n".join(raw_lines_text).strip()
        else:
            joined_nl: list[str] = []
            for lt in raw_lines_text:
                if joined_nl and not _REBUILD_LIST_LINE_RE.match(lt):
                    if joined_nl[-1].endswith("-") and not joined_nl[-1].endswith("--") and lt and lt[0].islower():
                        joined_nl[-1] = joined_nl[-1][:-1] + lt
                    else:
                        joined_nl[-1] = joined_nl[-1] + " " + lt
                else:
                    joined_nl.append(lt)
            text = "\n".join(re.sub(r"[ \t]+", " ", item).strip() for item in joined_nl if item.strip())
    else:
        # Clean hyphenation across wrapped prose lines
        joined_parts: list[str] = []
        for lt in raw_lines_text:
            if joined_parts and joined_parts[-1].endswith("-") and not joined_parts[-1].endswith("--") and lt and lt[0].islower():
                joined_parts[-1] = joined_parts[-1][:-1] + lt
            else:
                joined_parts.append(lt)
        text = re.sub(r"[ \t]+", " ", " ".join(joined_parts)).strip()
    if not text:
        return None

    new_raw_block = {"type": 0, "bbox": [x0, y0, x1, y1], "lines": valid_lines}
    return {
        "kind": "text",
        "bbox": [x0, y0, x1, y1],
        "text": text,
        "raw_block": new_raw_block,
        "avg_font_size": round(weighted_sz / total_chars, 2),
        "is_bold": (bold_chars / total_chars) >= 0.65,
        "is_italic": (italic_chars / total_chars) >= 0.65,
        "is_mono": is_mono,
        "is_top_margin": bool(template.get("is_top_margin", False)),
        "is_bottom_margin": bool(template.get("is_bottom_margin", False)),
        "is_margin": bool(template.get("is_margin", False)),
    }


def split_glued_equation_lines(
    raw_text_items: list[dict[str, Any]],
    page_width: float,
    body_font_size: float,
) -> list[dict[str, Any]]:
    """Detach math denominator/operator lines glued by PyMuPDF onto adjacent prose or table headers.

    Fixes two recurring LaTeX/PDF block-grouping errors:
    1. A display equation's denominator (e.g. `∂w`) glued onto the first line of the prose
       paragraph below it (`∂w  Because the gradient indicates...`).
    2. A math table's first formula row (e.g. `+ ∂(w+x)`) glued onto the table header row
       above it (`Op  Partial with respect to w`).
    """
    if not raw_text_items:
        return raw_text_items

    out: list[dict[str, Any]] = []
    for item in raw_text_items:
        if item.get("is_margin") or item.get("kind") != "text":
            out.append(item)
            continue
        raw_blk = item.get("raw_block") or {}
        lines = list(raw_blk.get("lines") or [])
        if len(lines) < 2:
            out.append(item)
            continue

        blk_x0 = float(item["bbox"][0])
        blk_w = max(1.0, float(item["bbox"][2]) - blk_x0)
        stats = [_line_text_and_math_stats(ln) for ln in lines]

        def _is_glued_math_fragment(idx: int) -> bool:
            txt, pw_cnt, m_ratio, lb = stats[idx]
            if not txt or pw_cnt > 1:
                return False
            lw = lb[2] - lb[0]
            has_math_sig = m_ratio >= 0.45 or bool(re.search(r"[∂∑∏∫∇⊗⊘=+\-]", txt))
            if not has_math_sig:
                return False
            return lw < blk_w * 0.45 or lb[0] > blk_x0 + 18.0 or len(txt) <= 18

        split_front = 0
        while split_front < len(lines) - 1 and _is_glued_math_fragment(split_front):
            # Confirm remaining lines start with genuine prose (at least 3 prose words)
            rem_prose = sum(stats[k][1] for k in range(split_front + 1, len(lines)))
            next_txt, _, _, next_lb = stats[split_front + 1]
            cur_lb = stats[split_front][3]
            is_indented_or_short = (
                cur_lb[0] > next_lb[0] + 15.0
                or (cur_lb[2] - cur_lb[0]) < blk_w * 0.25
                or (next_lb[1] - cur_lb[3]) >= body_font_size * 0.35
            )
            if rem_prose >= 3 and is_indented_or_short and next_txt and next_txt[0].isupper():
                split_front += 1
            else:
                break

        split_back = len(lines)
        while split_back > split_front + 1 and _is_glued_math_fragment(split_back - 1):
            # Detach trailing operator/equation row glued under a short non-math table header
            head_prose = sum(stats[k][1] for k in range(split_front, split_back - 1))
            head_math = max(stats[k][2] for k in range(split_front, split_back - 1))
            tail_txt = stats[split_back - 1][0]
            if (
                2 <= head_prose <= 14
                and head_math < 0.20
                and bool(re.search(r"[∂∑∏∫∇⊗⊘=+]", tail_txt))
            ):
                split_back -= 1
            else:
                break

        if split_front == 0 and split_back == len(lines):
            out.append(item)
            continue

        if split_front > 0:
            front_it = _rebuild_text_item_from_lines(item, lines[:split_front], body_font_size)
            if front_it:
                out.append(front_it)
        mid_it = _rebuild_text_item_from_lines(item, lines[split_front:split_back], body_font_size)
        if mid_it:
            out.append(mid_it)
        if split_back < len(lines):
            back_it = _rebuild_text_item_from_lines(item, lines[split_back:], body_font_size)
            if back_it:
                out.append(back_it)

    return out


def merge_overlapping_prose_items(
    raw_text_items: list[dict[str, Any]],
    page_width: float,
    body_font_size: float,
    *,
    is_two_col: bool = False,
    gutter_x: float | None = None,
) -> list[dict[str, Any]]:
    """Reassemble prose paragraphs split by PyMuPDF into overlapping blocks around tall inline math.

    Tall inline LaTeX expressions (`\\sum_i^n`, `\\frac{\\partial}{\\partial x} xy`, `\\frac{dy}{dx}`)
    cause PyMuPDF to emit 2-4 vertically overlapping text blocks for a single paragraph,
    scrambling sentence reading order and chopping fractions in half. Merging vertically
    overlapping same-column prose/inline-math blocks restores the true paragraph before
    equation clustering and inline-math tokenization.
    """
    if len(raw_text_items) < 2:
        return raw_text_items

    split_x = float(gutter_x) if (is_two_col and gutter_x is not None) else (page_width / 2.0)

    def _is_standalone_tall_equation(it: dict[str, Any]) -> bool:
        b = it["bbox"]
        bh = float(b[3]) - float(b[1])
        pw_cnt = _count_prose_words(it.get("text", ""))
        if pw_cnt > 3:
            return False
        # Wrapped 2-line prose/inline-math fragments starting at the left margin (x0 <= 14% page_w)
        # are ~28-33pt tall; only treat indented blocks or tall >=3.6x matrices/derivations as standalone equations.
        if float(b[0]) <= page_width * 0.14:
            return bh >= body_font_size * 3.6
        return bh >= body_font_size * 2.5

    def _is_prose_anchor(it: dict[str, Any]) -> bool:
        if (
            it.get("is_margin")
            or it.get("is_card")
            or it.get("is_callout")
            or it.get("is_code_box")
            or it.get("kind") != "text"
        ):
            return False
        if _is_standalone_tall_equation(it):
            return False
        pw_cnt = _count_prose_words(it.get("text", ""))
        b = it["bbox"]
        bw = float(b[2]) - float(b[0])
        return pw_cnt >= 3 and (bw >= page_width * 0.25 or float(b[0]) <= page_width * 0.18)

    def _same_column_overlap(ab: list[float], bb: list[float]) -> bool:
        v_ov = min(float(ab[3]), float(bb[3])) - max(float(ab[1]), float(bb[1]))
        if v_ov < 0.5:
            return False
        # Prevent cross-column merging on 2-column pages (using detected gutter when available)
        tol = 6.0 if is_two_col else 8.0
        a_left = float(ab[2]) <= split_x + tol
        a_right = float(ab[0]) >= split_x - tol
        b_left = float(bb[2]) <= split_x + tol
        b_right = float(bb[0]) >= split_x - tol
        if (a_left and b_right) or (a_right and b_left):
            return False
        h_gap = max(float(ab[0]), float(bb[0])) - min(float(ab[2]), float(bb[2]))
        max_h_gap = min(body_font_size * 2.5, 42.0) if is_two_col else min(body_font_size * 1.8, 28.0)
        if h_gap > max_h_gap:
            return False
        return True

    # Iterative union-find: grow each prose anchor's bounding box with overlapping same-column
    # prose and inline-math fragments until convergence (handles multi-line paragraphs split into 5-8 pieces).
    n = len(raw_text_items)
    parent = list(range(n))
    comp_bbox = [list(it["bbox"]) for it in raw_text_items]
    comp_has_prose = [_is_prose_anchor(it) for it in raw_text_items]
    tall_eq_flags = [_is_standalone_tall_equation(it) for it in raw_text_items]

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _is_heading_like(it: dict[str, Any]) -> bool:
        return (
            float(it.get("avg_font_size", body_font_size)) >= body_font_size * 1.18
            and bool(it.get("is_bold"))
        )

    def _is_skip_container(it: dict[str, Any]) -> bool:
        return bool(
            it.get("is_margin")
            or it.get("is_card")
            or it.get("is_callout")
            or it.get("is_code_box")
            or it.get("kind") != "text"
        )

    changed = True
    while changed:
        changed = False
        for i in range(n):
            if _is_skip_container(raw_text_items[i]) or tall_eq_flags[i]:
                continue
            ri = _find(i)
            for j in range(i + 1, n):
                if _is_skip_container(raw_text_items[j]) or tall_eq_flags[j]:
                    continue
                rj = _find(j)
                if ri == rj:
                    continue
                if not (comp_has_prose[ri] or comp_has_prose[rj]):
                    continue
                if _is_heading_like(raw_text_items[i]) != _is_heading_like(raw_text_items[j]):
                    continue
                if _same_column_overlap(comp_bbox[ri], comp_bbox[rj]):
                    cb_a, cb_b = comp_bbox[ri], comp_bbox[rj]
                    parent[rj] = ri
                    comp_bbox[ri] = [
                        min(cb_a[0], cb_b[0]),
                        min(cb_a[1], cb_b[1]),
                        max(cb_a[2], cb_b[2]),
                        max(cb_a[3], cb_b[3]),
                    ]
                    comp_has_prose[ri] = comp_has_prose[ri] or comp_has_prose[rj]
                    changed = True

    groups: dict[int, list[int]] = {}
    for idx in range(n):
        groups.setdefault(_find(idx), []).append(idx)

    merged_out: list[dict[str, Any]] = []
    for idxs in groups.values():
        if len(idxs) == 1:
            merged_out.append(raw_text_items[idxs[0]])
            continue
        all_lines: list[dict[str, Any]] = []
        for idx in idxs:
            all_lines.extend((raw_text_items[idx].get("raw_block") or {}).get("lines") or [])
        all_lines.sort(key=lambda ln: (round(float(ln["bbox"][1]) / 3.0), float(ln["bbox"][0])))
        rebuilt = _rebuild_text_item_from_lines(raw_text_items[idxs[0]], all_lines, body_font_size)
        if rebuilt is not None:
            rebuilt["was_prose_merged"] = True
            merged_out.append(rebuilt)
        else:
            merged_out.append(raw_text_items[idxs[0]])

    return merged_out


_MYANMAR_CHAR_RE = re.compile(r"[\u1000-\u109F]")
_SHORT_PROSE_CONNECTOR_RE = re.compile(
    r"^\s*(?:where|and|or|thus|hence|then|with|for|giving|yielding|so\s+that|which\s+gives|"
    r"we\s+have|we\s+get|here|note\s+that|such\s+that)[:.,;]?\s*$",
    re.IGNORECASE,
)


def _is_prose_barrier_text(text: str) -> bool:
    """Return True if text represents a genuine prose barrier (English, Burmese, or connector)."""
    s = (text or "").strip()
    if not s:
        return False
    if _count_prose_words(s) >= 3:
        return True
    if len(_MYANMAR_CHAR_RE.findall(s)) >= 4:
        return True
    if _SHORT_PROSE_CONNECTOR_RE.match(s) and not re.search(r"[=∂∑∏∫∇⊗⊘⊕+\-−]", s):
        return True
    return False


def _is_tiny_math_fragment(item: dict[str, Any], body_font_size: float) -> bool:
    """Detect small subscript/superscript/limit/numerator fragments split off by PyMuPDF."""
    text = str(item.get("text", "")).strip()
    if not text or len(text) > 24:
        return False
    # Reject genuine prose sentences, Burmese text, short English connectors, or section headings
    if _count_prose_words(text) >= 2:
        return False
    if len(_MYANMAR_CHAR_RE.findall(text)) >= 3:
        return False
    if _SHORT_PROSE_CONNECTOR_RE.match(text):
        return False
    if text.endswith(".") and len(text) > 6:
        return False
    # Check for math font, small sub/superscript size, or short symbol/variable token
    raw_block = item.get("raw_block") or {}
    for ln in raw_block.get("lines", []):
        for sp in ln.get("spans", []):
            if _MATH_FONT_RE.search(str(sp.get("font", ""))):
                return True
    if float(item.get("avg_font_size", body_font_size)) <= body_font_size * 0.92 and len(text) <= 10:
        return True
    # Short variable/number/operator tokens like "x", "i", "N", "1 N", "|x|", "0", "k=1"
    if len(text) <= 12 and not re.search(r"[A-Za-z]{4,}", text):
        return True
    return False


def merge_fragmented_equation_items(
    raw_text_items: list[dict[str, Any]],
    page_width: float,
    body_font_size: float,
    page_drawings: list[dict[str, Any]] | None = None,
    *,
    is_two_col: bool = False,
    gutter_x: float | None = None,
) -> list[dict[str, Any]]:
    """Cluster spatially adjacent LaTeX/PDF equation fragments into unified display equations.

    PyMuPDF often splits a single 2D display equation (fractions, large summation/integral
    operators, stacked limits, subscripts) into multiple nearby text blocks. Merging those
    fragments before emission produces a single clean 300 DPI crop instead of broken pieces,
    while strictly guarding against swallowing prose paragraphs between separate equations.
    """
    if not raw_text_items:
        return raw_text_items

    # Pre-analyze each non-margin text item for math signals
    analyses: list[MathAnalysis | None] = []
    for item in raw_text_items:
        if item.get("is_margin"):
            analyses.append(None)
        else:
            analyses.append(
                analyze_text_block_math(
                    item["raw_block"],
                    page_width=page_width,
                    body_font_size=body_font_size,
                    page_drawings=page_drawings,
                )
            )
        item["math_analysis"] = analyses[-1]

    eq_indices = [
        idx
        for idx, ana in enumerate(analyses)
        if ana is not None and ana.is_equation_block
    ]
    if not eq_indices:
        return raw_text_items

    frag_indices = [
        idx
        for idx, item in enumerate(raw_text_items)
        if idx not in eq_indices
        and not item.get("is_margin")
        and _is_tiny_math_fragment(item, body_font_size)
    ]

    # Track genuine prose paragraphs (English, Burmese, or connectors) so equation clustering NEVER bridges prose
    prose_indices = {
        idx
        for idx, item in enumerate(raw_text_items)
        if idx not in eq_indices
        and idx not in frag_indices
        and not item.get("is_margin")
        and _is_prose_barrier_text(item.get("text", ""))
    }
    prose_bboxes = [raw_text_items[idx]["bbox"] for idx in prose_indices]

    # Seed clusters from strong equation blocks, then iteratively grow with nearby
    # equation blocks and tiny math fragments (limits, numerators, denominators, indices).
    clusters: list[dict[str, Any]] = [
        {"members": [idx], "bbox": list(raw_text_items[idx]["bbox"])}
        for idx in eq_indices
    ]

    def _boxes_close(a: list[float], b: list[float], x_pad: float, y_pad: float) -> bool:
        return not (
            a[2] + x_pad < b[0]
            or b[2] + x_pad < a[0]
            or a[3] + y_pad < b[1]
            or b[3] + y_pad < a[1]
        )

    def _union_box(a: list[float], b: list[float]) -> list[float]:
        return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]

    def _crosses_column_gutter(a: list[float], b: list[float]) -> bool:
        if not is_two_col or gutter_x is None:
            return False
        h_gap = max(float(b[0]) - float(a[2]), float(a[0]) - float(b[2]))
        if h_gap < 10.0:
            return False
        a_left = float(a[2]) <= float(gutter_x) + 2.0
        a_right = float(a[0]) >= float(gutter_x) - 2.0
        b_left = float(b[2]) <= float(gutter_x) + 2.0
        b_right = float(b[0]) >= float(gutter_x) - 2.0
        return (a_left and b_right) or (b_left and a_right)

    def _has_prose_between(a: list[float], b: list[float]) -> bool:
        # Check if any same-column prose paragraph lies vertically between boxes a and b
        if a[3] <= b[1]:
            gap_y0, gap_y1 = a[3] - 2.0, b[1] + 2.0
        elif b[3] <= a[1]:
            gap_y0, gap_y1 = b[3] - 2.0, a[1] + 2.0
        else:
            return False
        u_x0 = min(float(a[0]), float(b[0]))
        u_x1 = max(float(a[2]), float(b[2]))
        both_left = bool(is_two_col and gutter_x is not None and u_x1 <= float(gutter_x) + 4.0)
        both_right = bool(is_two_col and gutter_x is not None and u_x0 >= float(gutter_x) - 4.0)
        for pb in prose_bboxes:
            p_cy = (float(pb[1]) + float(pb[3])) / 2.0
            if not (gap_y0 <= p_cy <= gap_y1):
                continue
            if not is_two_col or gutter_x is None:
                return True
            if both_left and float(pb[0]) < float(gutter_x):
                return True
            if both_right and float(pb[2]) > float(gutter_x):
                return True
            x_ov = min(u_x1, float(pb[2])) - max(u_x0, float(pb[0]))
            if x_ov >= 8.0:
                return True
        return False

    _STRICT_EQ_NUM_RE = re.compile(
        r"(?:^|\s)(?:\(\s*(?:[A-Z]\.\d+|\d+(?:\.\d+)*)[a-z]?\s*\)|\[\s*\d+(?:\.\d+)*\s*\])\s*$"
    )
    _LEAD_CONT_RE = re.compile(r"^(?:[=×·≤≥≠≈⇒→,]|(?:[+\-−]\s+))")
    _TRAIL_CONT_CHARS = ("+", "-", "−", "×", "·", "=", "≤", "≥", "≈", "→", "⇒", ",", "(", "[", "{")
    _REL_OP_RE = re.compile(r"[=≤≥≠≈≡⇒⇔]")

    def _strip_eq_num(text: str) -> str:
        return _STRICT_EQ_NUM_RE.sub("", text or "").strip()

    def _cluster_eq_numbers(cl: dict[str, Any]) -> set[str]:
        nums: set[str] = set()
        for m_idx in cl["members"]:
            it = raw_text_items[m_idx]
            txt = str(it.get("text") or "").strip()
            m_eq = _STRICT_EQ_NUM_RE.search(txt)
            if m_eq:
                nums.add(re.sub(r"\s+", "", m_eq.group(0)))
        return nums

    def _item_primary_font_size(it: dict[str, Any]) -> float:
        rb = it.get("raw_block") or {}
        weighted_sizes: list[tuple[float, int]] = []
        for ln in rb.get("lines") or []:
            for sp in ln.get("spans") or []:
                st = re.sub(r"\s+", "", str(sp.get("text") or ""))
                if st:
                    sz = float(sp.get("size", 0.0) or 0.0)
                    if sz > 0.0:
                        weighted_sizes.append((sz, len(st)))
        if weighted_sizes:
            weighted_sizes.sort(key=lambda pair: pair[0])
            total_chars = sum(w for _, w in weighted_sizes)
            # Upper-quartile char-weighted size ignores tiny subscripts AND single oversized matrix zeros
            target = total_chars * 0.75
            seen = 0
            for sz, w in weighted_sizes:
                seen += w
                if seen >= target:
                    return sz
        return float(it.get("avg_font_size", body_font_size) or body_font_size)

    def _cluster_dominant_font_size(cl: dict[str, Any]) -> float:
        sizes = [_item_primary_font_size(raw_text_items[m]) for m in cl["members"] if m in eq_indices]
        if not sizes:
            sizes = [_item_primary_font_size(raw_text_items[m]) for m in cl["members"]]
        sizes.sort()
        return sizes[len(sizes) // 2] if sizes else float(body_font_size)

    def _cluster_ordered_text(cl: dict[str, Any]) -> str:
        items = [raw_text_items[m] for m in sorted(set(cl["members"]))]
        items.sort(key=lambda it: (round(((it["bbox"][1] + it["bbox"][3]) / 2.0) / 8.0), it["bbox"][0]))
        return " ".join(str(it.get("text") or "").strip() for it in items if str(it.get("text") or "").strip()).strip()

    def _is_complete_equation_text(text: str) -> bool:
        core = _strip_eq_num(text)
        if not core:
            return False
        if _LEAD_CONT_RE.match(core) or core.endswith(_TRAIL_CONT_CHARS):
            return False
        m_rel = _REL_OP_RE.search(core)
        if not m_rel:
            return False
        lhs = core[: m_rel.start()].strip()
        rhs = core[m_rel.end() :].strip()
        return bool(lhs and rhs)

    def _has_operator_continuity(upper_txt: str, lower_txt: str) -> bool:
        u_core = _strip_eq_num(upper_txt)
        l_core = _strip_eq_num(lower_txt)
        if not u_core or not l_core:
            return False
        if u_core.endswith(_TRAIL_CONT_CHARS):
            return True
        if _LEAD_CONT_RE.match(l_core):
            return True
        return False

    def _can_merge_equation_clusters(cl_a: dict[str, Any], cl_b: dict[str, Any]) -> bool:
        box_a = cl_a["bbox"]
        box_b = cl_b["bbox"]
        if _crosses_column_gutter(box_a, box_b) or _has_prose_between(box_a, box_b):
            return False

        # Distinct explicit equation numbers always belong to separate equation blocks
        nums_a = _cluster_eq_numbers(cl_a)
        nums_b = _cluster_eq_numbers(cl_b)
        if nums_a and nums_b and nums_a != nums_b:
            return False

        # Incompatible substantial font sizes indicate separate display/inline equations
        fs_a = _cluster_dominant_font_size(cl_a)
        fs_b = _cluster_dominant_font_size(cl_b)
        if fs_a > body_font_size * 0.85 and fs_b > body_font_size * 0.85:
            if max(fs_a, fs_b) / max(1.0, min(fs_a, fs_b)) >= 1.35:
                return False

        # Horizontal alignment on the same baseline
        y_ov = min(box_a[3], box_b[3]) - max(box_a[1], box_b[1])
        min_h = max(1.0, min(box_a[3] - box_a[1], box_b[3] - box_b[1]))
        if y_ov >= 0.5 * min_h:
            if box_a[0] <= box_b[0]:
                left_cl, right_cl = cl_a, cl_b
            else:
                left_cl, right_cl = cl_b, cl_a
            h_gap = float(right_cl["bbox"][0]) - float(left_cl["bbox"][2])
            if h_gap > 42.0:
                return False
            if h_gap >= max(14.0, body_font_size * 1.4):
                left_txt = _cluster_ordered_text(left_cl)
                right_txt = _cluster_ordered_text(right_cl)
                if (
                    _is_complete_equation_text(left_txt)
                    and _is_complete_equation_text(right_txt)
                    and not _has_operator_continuity(left_txt, right_txt)
                ):
                    return False
            return True

        # Vertically stacked clusters: check x proximity, operator continuity, and semantic boundaries
        if (box_a[1] + box_a[3]) / 2.0 <= (box_b[1] + box_b[3]) / 2.0:
            upper_cl, lower_cl = cl_a, cl_b
        else:
            upper_cl, lower_cl = cl_b, cl_a
        ub, lb = upper_cl["bbox"], lower_cl["bbox"]
        x_gap = max(0.0, max(float(lb[0]) - float(ub[2]), float(ub[0]) - float(lb[2])))
        if x_gap > 42.0:
            return False

        upper_txt = _cluster_ordered_text(upper_cl)
        lower_txt = _cluster_ordered_text(lower_cl)
        op_cont = _has_operator_continuity(upper_txt, lower_txt)
        v_gap = float(lb[1]) - float(ub[3])
        y_pad_eff = max(16.0, body_font_size * 1.85) if op_cont else 16.0
        if v_gap > y_pad_eff:
            return False

        # If upper cluster already ended with an equation number and lower is a complete equation, keep separate
        upper_nums = _cluster_eq_numbers(upper_cl)
        if upper_nums and v_gap > -2.0 and not op_cont and _is_complete_equation_text(lower_txt):
            return False

        # Two unnumbered complete equations without operator continuity merge only when tightly stacked (e.g. shared alignment block)
        if not op_cont and _is_complete_equation_text(upper_txt) and _is_complete_equation_text(lower_txt):
            tight_limit = max(10.0, body_font_size * 0.95)
            if v_gap > tight_limit:
                return False

        return True

    # Merge nearby equation clusters (horizontal same-line fragments or stacked 2D parts)
    changed = True
    while changed:
        changed = False
        i = 0
        while i < len(clusters):
            j = i + 1
            while j < len(clusters):
                if _can_merge_equation_clusters(clusters[i], clusters[j]):
                    clusters[i]["members"].extend(clusters[j]["members"])
                    clusters[i]["bbox"] = _union_box(clusters[i]["bbox"], clusters[j]["bbox"])
                    clusters.pop(j)
                    changed = True
                else:
                    j += 1
            i += 1

    # Absorb orphan tiny math fragments (e.g. summation bounds 'x', 'i', 'N', detached '∂w')
    absorbed_frags: set[int] = set()
    changed = True
    while changed:
        changed = False
        for f_idx in frag_indices:
            if f_idx in absorbed_frags:
                continue
            fb = raw_text_items[f_idx]["bbox"]
            for cl in clusters:
                if (
                    _boxes_close(cl["bbox"], fb, x_pad=34.0, y_pad=22.0)
                    and not _crosses_column_gutter(cl["bbox"], fb)
                    and not _has_prose_between(cl["bbox"], fb)
                ):
                    cl["members"].append(f_idx)
                    cl["bbox"] = _union_box(cl["bbox"], fb)
                    absorbed_frags.add(f_idx)
                    changed = True
                    break

    # One final pass to merge clusters that became connected after absorbing fragments
    changed = True
    while changed:
        changed = False
        i = 0
        while i < len(clusters):
            j = i + 1
            while j < len(clusters):
                if _can_merge_equation_clusters(clusters[i], clusters[j]):
                    clusters[i]["members"].extend(clusters[j]["members"])
                    clusters[i]["bbox"] = _union_box(clusters[i]["bbox"], clusters[j]["bbox"])
                    clusters.pop(j)
                    changed = True
                else:
                    j += 1
            i += 1

    # Expand cluster bbox slightly to include nearby fraction bars / radical drawings
    if page_drawings:
        for cl in clusters:
            cb = cl["bbox"]
            for d in page_drawings:
                rect = d.get("rect")
                if rect is None:
                    continue
                rb = [float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)]
                rw = rb[2] - rb[0]
                rh = rb[3] - rb[1]
                if rw > page_width * 0.85 or rh > 80.0:
                    continue
                if _boxes_close(cb, rb, x_pad=6.0, y_pad=6.0) and not _crosses_column_gutter(cb, rb):
                    cb = _union_box(cb, rb)
            cl["bbox"] = cb

    # Absorb any unassigned non-margin non-prose text block substantially covered (>65%) by a merged equation cluster
    def _overlap_ratio(inner: list[float], outer: list[float]) -> float:
        x0 = max(inner[0], outer[0])
        y0 = max(inner[1], outer[1])
        x1 = min(inner[2], outer[2])
        y1 = min(inner[3], outer[3])
        if x1 <= x0 or y1 <= y0:
            return 0.0
        inter = (x1 - x0) * (y1 - y0)
        area = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
        return inter / area

    assigned_members: set[int] = {m for cl in clusters for m in cl["members"]}
    for cl in clusters:
        if len(cl["members"]) < 2:
            continue
        cb = cl["bbox"]
        for idx, item in enumerate(raw_text_items):
            if idx in assigned_members or idx in prose_indices or item.get("is_margin"):
                continue
            if not _crosses_column_gutter(item["bbox"], cb) and _overlap_ratio(item["bbox"], cb) >= 0.65:
                cl["members"].append(idx)
                assigned_members.add(idx)

    consumed: set[int] = set()
    merged_items: list[dict[str, Any]] = []

    for cl in clusters:
        members = sorted(set(cl["members"]))
        consumed.update(members)
        if len(members) == 1:
            merged_items.append(raw_text_items[members[0]])
            continue

        # Sort fragments top-to-bottom (by vertical midpoint band), left-to-right for deterministic reading order
        member_items = [raw_text_items[m] for m in members]
        member_items.sort(key=lambda it: (round(((it["bbox"][1] + it["bbox"][3]) / 2.0) / 8.0), it["bbox"][0]))
        combined_text = " ".join(it["text"] for it in member_items if it.get("text")).strip()
        eq_num = None
        all_reasons: list[str] = ["merged_equation_fragments"]
        for it in member_items:
            ana = it.get("math_analysis")
            if ana:
                if ana.equation_number and not eq_num:
                    eq_num = ana.equation_number
                for r in ana.reasons:
                    if r not in all_reasons:
                        all_reasons.append(r)

        merged_analysis = MathAnalysis(
            is_equation_block=True,
            has_inline_math=False,
            math_mode="image_fallback",
            confidence=0.95,
            reasons=all_reasons,
            equation_number=eq_num,
            inline_math_spans=[],
        )
        first = member_items[0]
        merged_lines: list[dict[str, Any]] = []
        for it in member_items:
            rb = it.get("raw_block")
            if isinstance(rb, dict) and rb.get("lines"):
                merged_lines.extend(rb["lines"])
        merged_raw_block = dict(
            first["raw_block"],
            bbox=list(cl["bbox"]),
            lines=merged_lines or list((first["raw_block"] or {}).get("lines") or []),
        )
        merged_items.append(
            {
                "kind": "text",
                "bbox": cl["bbox"],
                "text": combined_text,
                "raw_block": merged_raw_block,
                "avg_font_size": first["avg_font_size"],
                "is_bold": False,
                "is_italic": False,
                "is_mono": False,
                "is_top_margin": False,
                "is_bottom_margin": False,
                "is_margin": False,
                "math_analysis": merged_analysis,
            }
        )

    for idx, item in enumerate(raw_text_items):
        if idx not in consumed:
            merged_items.append(item)

    return merged_items


def compute_safe_equation_clip_rect(
    page: fitz.Page,
    bbox: list[float],
    pad_x_pt: float = 4.0,
    pad_y_pt: float = 2.5,
) -> tuple[fitz.Rect, bool, bool]:
    """Compute a neighbor-aware tight clip rect for an equation crop.

    Measures vertical and horizontal distance to nearest non-equation text lines
    on the page and clamps top/bottom/side padding so adjacent prose ascenders
    or descenders do not bleed into the equation crop.

    Returns:
        (clip_rect, tight_top, tight_bottom) where tight_* flags indicate a
        neighboring non-equation line sits within 3.5pt of that vertical edge.
    """
    rot = int(getattr(page, "rotation", 0) or 0) % 360
    if rot != 0:
        cropbox = page.cropbox
        page_rect = fitz.Rect(0.0, 0.0, float(cropbox.width), float(cropbox.height))
    else:
        page_rect = page.rect
    bx0, by0, bx1, by1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])

    desired_x0 = max(float(page_rect.x0), bx0 - pad_x_pt)
    desired_x1 = min(float(page_rect.x1), bx1 + pad_x_pt)
    desired_y0 = max(float(page_rect.y0), by0 - pad_y_pt)
    desired_y1 = min(float(page_rect.y1), by1 + pad_y_pt)

    nearest_above_y1: float | None = None
    nearest_below_y0: float | None = None
    nearest_left_x1: float | None = None
    nearest_right_x0: float | None = None

    try:
        pdict = page.get_text("dict")
    except Exception:
        pdict = {"blocks": []}

    for blk in pdict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            lb = ln.get("bbox")
            if not lb or len(lb) != 4:
                continue
            lx0, ly0, lx1, ly1 = float(lb[0]), float(lb[1]), float(lb[2]), float(lb[3])
            ltxt = "".join(str(sp.get("text", "")) for sp in ln.get("spans", [])).strip()
            if not ltxt:
                continue

            # Ignore lines that belong inside the equation bbox itself
            y_ov = min(ly1, by1) - max(ly0, by0)
            x_ov = min(lx1, bx1) - max(lx0, bx0)
            lh = max(1e-6, ly1 - ly0)
            lw = max(1e-6, lx1 - lx0)
            if y_ov > 0 and x_ov > 0 and (y_ov / lh) >= 0.55 and (x_ov / lw) >= 0.45:
                continue

            # Check lines horizontally overlapping the desired crop band
            crop_x_ov = min(lx1, desired_x1) - max(lx0, desired_x0)
            if crop_x_ov > 0.5:
                l_cy = (ly0 + ly1) / 2.0
                if l_cy < by0 + 2.0 and ly1 <= by0 + 6.0:
                    if nearest_above_y1 is None or ly1 > nearest_above_y1:
                        nearest_above_y1 = ly1
                elif l_cy > by1 - 2.0 and ly0 >= by1 - 6.0:
                    if nearest_below_y0 is None or ly0 < nearest_below_y0:
                        nearest_below_y0 = ly0

            # Check side-adjacent prose lines vertically overlapping the equation band
            if y_ov > 1.5:
                l_cx = (lx0 + lx1) / 2.0
                if l_cx < bx0 and lx1 <= bx0 + 2.0:
                    if nearest_left_x1 is None or lx1 > nearest_left_x1:
                        nearest_left_x1 = lx1
                elif l_cx > bx1 and lx0 >= bx1 - 2.0:
                    if nearest_right_x0 is None or lx0 < nearest_right_x0:
                        nearest_right_x0 = lx0

    tight_top = False
    if nearest_above_y1 is not None:
        gap_above = by0 - nearest_above_y1
        if gap_above <= 3.5:
            tight_top = True
        if gap_above > 0.4:
            # Leave at least 35% of the gap (min 0.5pt) clear below the line above
            safe_y0 = nearest_above_y1 + max(0.5, gap_above * 0.35)
            desired_y0 = max(desired_y0, safe_y0)
        else:
            # Font descent box touches/overlaps equation top: do not pad outward
            desired_y0 = max(desired_y0, by0)

    tight_bottom = False
    if nearest_below_y0 is not None:
        gap_below = nearest_below_y0 - by1
        if gap_below <= 3.5:
            tight_bottom = True
        if gap_below > 0.4:
            safe_y1 = nearest_below_y0 - max(0.5, gap_below * 0.35)
            desired_y1 = min(desired_y1, safe_y1)
        else:
            desired_y1 = min(desired_y1, by1)

    if nearest_left_x1 is not None:
        gap_left = bx0 - nearest_left_x1
        if gap_left > 0.4:
            desired_x0 = max(desired_x0, nearest_left_x1 + max(0.5, gap_left * 0.35))
        else:
            desired_x0 = max(desired_x0, bx0)

    if nearest_right_x0 is not None:
        gap_right = nearest_right_x0 - bx1
        if gap_right > 0.4:
            desired_x1 = min(desired_x1, nearest_right_x0 - max(0.5, gap_right * 0.35))
        else:
            desired_x1 = min(desired_x1, bx1)

    # Guarantee valid non-empty rectangle
    if desired_x1 <= desired_x0 + 1.0:
        desired_x0, desired_x1 = bx0, bx1
    if desired_y1 <= desired_y0 + 1.0:
        desired_y0, desired_y1 = by0, by1

    clip = fitz.Rect(
        max(float(page_rect.x0), desired_x0),
        max(float(page_rect.y0), desired_y0),
        min(float(page_rect.x1), desired_x1),
        min(float(page_rect.y1), desired_y1),
    )
    if rot != 0:
        rot_clip = clip * page.rotation_matrix
        clipped = rot_clip & page.rect
        clip = clipped if not clipped.is_empty else rot_clip
    return clip, tight_top, tight_bottom


def _trim_edge_bleed_pixmap(
    pix: fitz.Pixmap,
    trim_top: bool,
    trim_bottom: bool,
    max_bleed_px: int = 20,
    white_pad_px: int = 6,
) -> fitz.Pixmap:
    """Remove disconnected edge-touching ascender/descender bleed on tight crops.

    Only operates on edges flagged as adjacent to another text line (`trim_top` /
    `trim_bottom`). Uses a bounded 8-connected flood-fill from dark pixels touching
    row `0` (top) or row `h-1` (bottom): any connected ink component completely
    contained within `max_bleed_px` of that outer edge (i.e. disconnected from the
    equation glyphs) is whitened, handling both full-width and columnar bleed
    (e.g. derivative tables) without ever clipping real equation glyphs. Finally
    trims empty outer whitespace and adds a clean uniform white margin.
    """
    w, h, n = pix.width, pix.height, pix.n
    if w <= 2 or h <= 8 or n < 3 or (not trim_top and not trim_bottom):
        return pix

    buf = bytearray(pix.samples)
    row_bytes = w * n
    ink_thresh = 238
    limit = min(max_bleed_px, max(4, h // 3))

    def _is_dark(x: int, y: int) -> bool:
        off = y * row_bytes + x * n
        return buf[off] < ink_thresh or buf[off + 1] < ink_thresh or buf[off + 2] < ink_thresh

    def _clean_edge(is_top: bool) -> bool:
        seed_rows = (0, 1) if is_top else (h - 1, h - 2)
        y_min = 0 if is_top else max(0, h - 1 - limit)
        y_max = min(h - 1, limit) if is_top else (h - 1)
        boundary_stop = y_max if is_top else y_min

        visited: set[tuple[int, int]] = set()
        modified = False

        for sy in seed_rows:
            if sy < 0 or sy >= h:
                continue
            for sx in range(w):
                if (sx, sy) in visited or not _is_dark(sx, sy):
                    continue
                # BFS this connected dark component within the edge band
                comp: list[tuple[int, int]] = []
                stack = [(sx, sy)]
                visited.add((sx, sy))
                reaches_body = False
                while stack:
                    cx, cy = stack.pop()
                    comp.append((cx, cy))
                    if cy == boundary_stop:
                        reaches_body = True
                    for dy in (-1, 0, 1):
                        ny = cy + dy
                        if ny < y_min or ny > y_max:
                            continue
                        for dx in (-1, 0, 1):
                            if dx == 0 and dy == 0:
                                continue
                            nx = cx + dx
                            if 0 <= nx < w and (nx, ny) not in visited and _is_dark(nx, ny):
                                visited.add((nx, ny))
                                stack.append((nx, ny))

                # Only erase components strictly disconnected from the equation body
                if not reaches_body and comp:
                    for px, py in comp:
                        off = py * row_bytes + px * n
                        buf[off] = 255
                        buf[off + 1] = 255
                        buf[off + 2] = 255
                    modified = True
        return modified

    cleaned_top = _clean_edge(True) if trim_top else False
    cleaned_bot = _clean_edge(False) if trim_bottom else False

    if not cleaned_top and not cleaned_bot:
        return pix

    def _row_has_ink(row_idx: int) -> bool:
        start = row_idx * row_bytes
        return min(buf[start : start + row_bytes]) < 242

    top_cut = 0
    if cleaned_top:
        while top_cut < h - 6 and not _row_has_ink(top_cut):
            top_cut += 1

    bottom_cut = h
    if cleaned_bot:
        while bottom_cut > top_cut + 6 and not _row_has_ink(bottom_cut - 1):
            bottom_cut -= 1

    pad_top = white_pad_px if cleaned_top else 0
    pad_bot = white_pad_px if cleaned_bot else 0
    new_h = (bottom_cut - top_cut) + pad_top + pad_bot
    white_row = bytes([255]) * row_bytes

    out_buf = bytearray()
    if pad_top:
        out_buf.extend(white_row * pad_top)
    out_buf.extend(buf[top_cut * row_bytes : bottom_cut * row_bytes])
    if pad_bot:
        out_buf.extend(white_row * pad_bot)

    return fitz.Pixmap(pix.colorspace, w, new_h, bytes(out_buf), pix.alpha)


def render_equation_crop(
    page: fitz.Page,
    bbox: list[float],
    assets_dir: Path,
    block_id: str,
    dpi: int = 300,
    pad_x_pt: float = 4.0,
    pad_y_pt: float = 2.5,
) -> tuple[str, int, int]:
    """Render a high-DPI neighbor-aware tight crop of a complex/unreliable equation."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    clip, tight_top, tight_bottom = compute_safe_equation_clip_rect(
        page=page,
        bbox=bbox,
        pad_x_pt=pad_x_pt,
        pad_y_pt=pad_y_pt,
    )
    pix = page.get_pixmap(clip=clip, dpi=dpi, alpha=False)
    rot = int(getattr(page, "rotation", 0) or 0) % 360
    pix = _trim_edge_bleed_pixmap(
        pix,
        trim_top=(tight_top and rot == 0),
        trim_bottom=(tight_bottom and rot == 0),
        max_bleed_px=max(14, int(round(dpi * 0.065))),
        white_pad_px=max(4, int(round(dpi * 0.02))),
    )
    out_path = assets_dir / f"eq_{block_id}.png"
    pix.save(str(out_path))
    return str(out_path), pix.width, pix.height


# ---------------------------------------------------------------------------
# TeX / Math Font Decoding & Protected Inline Math (`[[IMATH_NNN]]`) Engine
# ---------------------------------------------------------------------------

_BOLD_MATH_FONT_RE = re.compile(
    r"(?:CMBX|CMMIB|CMBSY|LMBX|CMB\d|STIX.*Bold|CambriaMath.*Bold|MTBX|Math.*Bold)",
    re.IGNORECASE,
)
_CMEX_MAP: dict[str, tuple[str, str]] = {
    "P": ("sum", "∑"),
    "X": ("sum", "∑"),
    "Q": ("product", "∏"),
    "Y": ("product", "∏"),
    "R": ("integral", "∫"),
    "Z": ("integral", "∫"),
}
_UNICODE_TO_TYPST: dict[str, str] = {
    "⊗": "times.o",
    "⊘": "slash.o",
    "⊕": "plus.o",
    "·": "dot.op",
    "⋅": "dot.op",
    "×": "times",
    "−": "-",
    "≤": "<=",
    "≥": ">=",
    "≠": "!=",
    "≈": "approx",
    "≡": "equiv",
    "⇒": "=>",
    "⇔": "<=>",
    "→": "->",
    "←": "<-",
    "∂": "partial",
    "∇": "nabla",
    "∑": "sum",
    "∏": "product",
    "∫": "integral",
    "∞": "infinity",
    "±": "plus.minus",
    "∈": "in",
    "∉": "in.not",
    "⊂": "subset",
    "⊆": "subset.eq",
    "ℝ": "RR",
    "ℕ": "NN",
    "ℤ": "ZZ",
    "ℚ": "QQ",
    "ℂ": "CC",
    "‖": "bar.v.double",
    "⃝": "circle.stroked",
    "○": "circle.stroked",
    "◦": "compose",
    "′": "'",
    "|": "bar.v",
    "α": "alpha",
    "β": "beta",
    "γ": "gamma",
    "δ": "delta",
    "ε": "epsilon",
    "ϵ": "epsilon",
    "ζ": "zeta",
    "η": "eta",
    "θ": "theta",
    "ι": "iota",
    "κ": "kappa",
    "λ": "lambda",
    "μ": "mu",
    "ν": "nu",
    "ξ": "xi",
    "π": "pi",
    "ρ": "rho",
    "σ": "sigma",
    "τ": "tau",
    "υ": "upsilon",
    "φ": "phi",
    "ϕ": "phi.alt",
    "χ": "chi",
    "ψ": "psi",
    "ω": "omega",
    "Γ": "Gamma",
    "Δ": "Delta",
    "∆": "Delta",
    "Θ": "Theta",
    "Λ": "Lambda",
    "Ξ": "Xi",
    "Π": "Pi",
    "Σ": "Sigma",
    "Φ": "Phi",
    "Ψ": "Psi",
    "Ω": "Omega",
}
_MATH_QUOTED_WORDS: frozenset[str] = frozenset(
    {
        "diag", "softmax", "relu", "sgn", "sign", "rank", "trace", "tr",
        "activation", "target", "vec", "bias", "loss", "condition",
        "substituting", "for", "and", "or", "with", "let", "where", "from", "to",
        "identity", "matrix", "is", "the", "ones", "on", "diagonal", "th",
        "vector", "scalar", "rule", "derivative", "total", "in", "by", "of",
        "else", "if", "then", "row", "col", "columns", "rows", "sum",
    }
)
_MYANMAR_MATH_RUN_RE = re.compile(
    r'#text\([^\]]*\)\[[^\]]*\]|"([^"]*[\u1000-\u109F][^"]*)"|([\u1000-\u109F][\u1000-\u109F\u200B\u2060\s]*[\u1000-\u109F]|[\u1000-\u109F])'
)


def wrap_burmese_in_typst_math(typst_expr: str) -> str:
    """Wrap Myanmar Unicode labels inside Typst math expressions with explicit Burmese fonts."""
    if not typst_expr or not re.search(r"[\u1000-\u109F]", typst_expr):
        return typst_expr

    def _sub(match: re.Match[str]) -> str:
        quoted = match.group(1)
        bare = match.group(2)
        run = quoted if quoted is not None else bare
        if not run:
            return match.group(0)
        clean = run.strip()
        lead = "" if quoted is not None else run[: len(run) - len(run.lstrip())]
        trail = "" if quoted is not None else run[len(run.rstrip()) :]
        return f'{lead}#text(font: ("Pyidaungsu", "Noto Serif Myanmar", "Noto Sans Myanmar"))[{clean}]{trail}'

    return _MYANMAR_MATH_RUN_RE.sub(_sub, typst_expr)
_ACCENT_CHARS: dict[str, str] = {
    "ˆ": "hat",
    "^": "hat",
    "˜": "tilde",
    "¯": "macron",
    "⃗": "arrow",
    "\u20d7": "arrow",
    "˙": "dot",
}
_TYPST_BUILTIN_FUNCS: frozenset[str] = frozenset(
    {"sin", "cos", "tan", "sec", "csc", "cot", "exp", "log", "ln", "lim", "max", "min", "det", "dim", "ker", "arg", "sup", "inf", "mod"}
)


def _is_bold_vector_token(
    text: str,
    font_name: str,
    *,
    block_has_math_font: bool = True,
) -> bool:
    """Detect bold single-character math vectors (e.g. CMBX10 `w`, `x`, `y`, `0`, `1`, `X`)."""
    s = text.strip()
    if not s or len(s) > 2:
        return False
    if not _BOLD_MATH_FONT_RE.search(font_name):
        return False
    # Never hijack non-math prose markers/articles unless the block actually uses math fonts
    if not block_has_math_font:
        return False
    if re.fullmatch(r"[A-Za-z]", s):
        return True
    if s in ("0", "1"):
        return True
    return False


def _is_math_span_token(sp: dict[str, Any], base_y: float, body_font_size: float) -> bool:
    """Classify whether a PyMuPDF span inside a prose line is mathematical."""
    raw = str(sp.get("text", ""))
    s = raw.strip()
    if not s:
        return False
    fn = str(sp.get("font", ""))
    sz = float(sp.get("size", body_font_size) or body_font_size)
    origin = sp.get("origin")
    oy = float(origin[1]) if (origin and len(origin) >= 2) else float(sp["bbox"][3])
    if _MATH_FONT_RE.search(fn):
        return True
    if _is_bold_vector_token(s, fn):
        return True
    if s in _ACCENT_CHARS:
        return True
    if sz <= body_font_size * 0.86 and abs(oy - base_y) >= 1.3 and len(s) <= 8:
        return True
    if any(_is_math_unicode_char(c) or c in "⊗⊘⊕·×−≤≥≠≈≡⇒→∂∇∑∏∫∞±∈⃗⃝′" for c in s):
        return True
    return False


def _is_math_connector_span(sp: dict[str, Any]) -> bool:
    """Detect short Roman/ASCII operator/delimiter/func spans bridging adjacent math spans."""
    s = str(sp.get("text", "")).strip()
    if not s:
        return True
    if len(s) <= 10 and re.fullmatch(r"[\s=\+\-\*/\(\)\[\]\{\}\|,;:0-9\.]+", s):
        # Never bridge across a sentence-ending period followed by prose
        if s == "." or s == ";" or s == ":":
            return False
        return True
    # Common math function names / short identifiers inside formulas like max(0, x), sum(w ⊗ x), diag(x)
    low = re.sub(r"[\(\)\[\],\s0-9]", "", s).lower()
    if low in _MATH_FUNC_WORDS or low in ("activation", "target", "vec"):
        return True
    return False


def _encode_typst_math_atom(text: str, font_name: str) -> tuple[str, str]:
    """Encode a single span's text into `(typst_atom, clean_fallback_text)`."""
    if _LARGE_OP_FONT_RE.search(font_name):
        t_parts: list[str] = []
        f_parts: list[str] = []
        for ch in text:
            if ch in _CMEX_MAP:
                t_parts.append(_CMEX_MAP[ch][0])
                f_parts.append(_CMEX_MAP[ch][1])
            elif ch.strip():
                t_parts.append(f"\\{ch}" if ch in ('"', "\\", "$", "#") else ch)
                f_parts.append(ch)
        return " ".join(t_parts), "".join(f_parts)

    s = text.strip()
    if not s:
        return "", ""

    # Handle negated equals combining slash `̸=`
    s = s.replace("̸=", "≠").replace("̸ =", "≠")

    is_bold_vec = _is_bold_vector_token(s, font_name)
    if is_bold_vec:
        return f"bold({s})", s

    # Multi-letter known math words / identifiers (even when set in CMMI/CMTI like activation(x), sum(x), diag(x))
    if re.fullmatch(r"[A-Za-z]{2,}", s):
        low_s = s.lower()
        if low_s in _MATH_QUOTED_WORDS or not _MATH_FONT_RE.search(font_name):
            return f'"{s}"', s
        if low_s in _TYPST_BUILTIN_FUNCS:
            return low_s, s
        # Multi-letter italic variable sequence in CMMI/CMBX (e.g. dx, yx, df, du, fg):
        # split character-by-character so Typst renders italic variables instead of throwing `unknown variable`.
        if _BOLD_MATH_FONT_RE.search(font_name):
            return " ".join(f"bold({c})" for c in s), s
        return " ".join(s), s

    # Tokenize into chars/identifiers/numbers/symbols
    t_out: list[str] = []
    f_out: list[str] = []
    idx = 0
    while idx < len(s):
        ch = s[idx]
        if ch.isspace():
            idx += 1
            continue
        if ch in _UNICODE_TO_TYPST:
            t_out.append(_UNICODE_TO_TYPST[ch])
            f_out.append(ch)
            idx += 1
            continue
        # Multi-letter ASCII word (known math functions or non-math-font words)
        if ch.isalpha():
            m = re.match(r"[A-Za-z]+", s[idx:])
            if m and len(m.group(0)) >= 2:
                word = m.group(0)
                low_w = word.lower()
                if low_w in _MATH_QUOTED_WORDS or not _MATH_FONT_RE.search(font_name):
                    t_out.append(f'"{word}"')
                    f_out.append(word)
                    idx += len(word)
                    continue
                if low_w in _TYPST_BUILTIN_FUNCS:
                    t_out.append(low_w)
                    f_out.append(word)
                    idx += len(word)
                    continue
                # Split glued math-font variable sequences (e.g. `yx`, `dx`) into single Typst variables
                for vc in word:
                    t_out.append(f"bold({vc})" if _BOLD_MATH_FONT_RE.search(font_name) else vc)
                    f_out.append(vc)
                idx += len(word)
                continue
        if ch == "/":
            t_out.append("slash")
            f_out.append("/")
            idx += 1
            continue
        if ch.isdigit():
            m = re.match(r"\d+(?:\.\d+)?", s[idx:])
            num = m.group(0) if m else ch
            t_out.append(num)
            f_out.append(num)
            idx += len(num)
            continue
        # Escape quotes/backslashes inside Typst math
        if ch in ('"', "\\", "$", "#"):
            t_out.append(f"\\{ch}")
            f_out.append(ch)
        else:
            t_out.append(ch)
            f_out.append(ch)
        idx += 1

    return " ".join(t_out), "".join(f_out)


def _run_has_2d_stacking(
    run_spans: list[dict[str, Any]],
    run_bbox: list[float],
    body_font_size: float,
    page_drawings: list[dict[str, Any]] | None,
) -> bool:
    """Return True when an inline math run contains a 2D fraction bar, stacked limits, or CMEX op."""
    for sp in run_spans:
        if _LARGE_OP_FONT_RE.search(str(sp.get("font", ""))):
            return True
    if _has_fraction_bar_drawing(run_bbox, page_drawings):
        return True
    # Check for stacked numerator/denominator spans (excluding accent spans over single chars)
    non_acc = [
        sp for sp in run_spans
        if str(sp.get("text", "")).strip() and str(sp.get("text", "")).strip() not in _ACCENT_CHARS
    ]
    for i in range(len(non_acc)):
        ab = non_acc[i]["bbox"]
        acy = (float(ab[1]) + float(ab[3])) / 2.0
        for j in range(i + 1, len(non_acc)):
            bb = non_acc[j]["bbox"]
            bcy = (float(bb[1]) + float(bb[3])) / 2.0
            dy = abs(acy - bcy)
            if dy < body_font_size * 0.45:
                continue
            x_ov = min(float(ab[2]), float(bb[2])) - max(float(ab[0]), float(bb[0]))
            min_w = max(1.0, min(float(ab[2]) - float(ab[0]), float(bb[2]) - float(bb[0])))
            if x_ov > 0 and (x_ov / min_w) >= 0.35:
                return True
    return False


def _compile_1d_run_to_typst(
    run_spans: list[dict[str, Any]],
    base_y: float,
    body_font_size: float,
) -> tuple[str, str]:
    """Convert a 1D inline math run (with optional bold vectors, accents, sub/superscripts) into Typst math."""
    # Sort left-to-right; deduplicate exact overlapping spans (e.g. overprinted TeX glyphs)
    ordered = sorted(run_spans, key=lambda sp: (float(sp["bbox"][0]), float(sp["bbox"][1])))
    dedup: list[dict[str, Any]] = []
    for sp in ordered:
        st = str(sp.get("text", "")).strip()
        if not st:
            continue
        if dedup:
            prev = dedup[-1]
            if (
                str(prev.get("text", "")).strip() == st
                and abs(float(prev["bbox"][0]) - float(sp["bbox"][0])) <= 1.8
                and abs(float(prev["bbox"][1]) - float(sp["bbox"][1])) <= 1.8
            ):
                continue
        dedup.append(sp)

    # Separate TeX accent spans (`ˆ`, `⃗`) and attach them to horizontally overlapping base spans
    accents: list[tuple[str, list[float]]] = []
    regular: list[dict[str, Any]] = []
    for sp in dedup:
        st = str(sp.get("text", "")).strip()
        if st in _ACCENT_CHARS and (float(sp["bbox"][2]) - float(sp["bbox"][0])) <= body_font_size * 1.1:
            accents.append((_ACCENT_CHARS[st], [float(v) for v in sp["bbox"]]))
        else:
            regular.append(sp)

    accent_for_idx: dict[int, str] = {}
    for acc_cmd, ab in accents:
        acx = (ab[0] + ab[2]) / 2.0
        best_i: int | None = None
        best_dist = float("inf")
        for idx, sp in enumerate(regular):
            sb = sp["bbox"]
            scx = (float(sb[0]) + float(sb[2])) / 2.0
            dist = abs(acx - scx)
            if dist <= body_font_size * 0.85 and dist < best_dist:
                best_dist = dist
                best_i = idx
        if best_i is not None and best_i not in accent_for_idx:
            accent_for_idx[best_i] = acc_cmd

    # Each entry: [base_typst, base_fallback, list_of_sub_t, list_of_sub_f, list_of_sup_t, list_of_sup_f, can_attach_script]
    entries: list[dict[str, Any]] = []
    _NO_ATTACH_TAIL = (
        "(", "[", "{", "=", "+", "-", ",", "<=", ">=", "!=", "->", "=>", "<=>",
        "dot.op", "times", "times.o", "slash.o", "plus.o", "bar.v", "slash",
    )

    for idx, sp in enumerate(regular):
        st = str(sp.get("text", "")).strip()
        fn = str(sp.get("font", ""))
        sz = float(sp.get("size", body_font_size) or body_font_size)
        origin = sp.get("origin")
        oy = float(origin[1]) if (origin and len(origin) >= 2) else float(sp["bbox"][3])
        dy = oy - base_y  # positive = lower (subscript), negative = higher (superscript)

        t_atom, f_atom = _encode_typst_math_atom(st, fn)
        if not t_atom:
            continue

        acc = accent_for_idx.get(idx)
        if acc:
            t_atom = f"{acc}({t_atom})"

        is_script_sz = sz <= body_font_size * 0.88
        can_attach = bool(entries) and not entries[-1]["raw_base_t"].endswith(_NO_ATTACH_TAIL)
        if is_script_sz and dy >= 0.85 and can_attach:
            entries[-1]["sub_t"].append(t_atom.strip())
            entries[-1]["sub_f"].append(f_atom)
        elif is_script_sz and dy <= -0.85 and can_attach:
            sup_clean = t_atom.strip()
            if sup_clean == "'" and not entries[-1]["sup_t"] and not entries[-1]["sub_t"]:
                entries[-1]["prime"] = entries[-1].get("prime", "") + "'"
            else:
                entries[-1]["sup_t"].append(sup_clean)
                entries[-1]["sup_f"].append(f_atom)
        else:
            entries.append(
                {
                    "raw_base_t": t_atom.strip(),
                    "base_t": t_atom,
                    "base_f": f_atom,
                    "sub_t": [],
                    "sub_f": [],
                    "sup_t": [],
                    "sup_f": [],
                    "prime": "",
                }
            )

    typst_tokens: list[str] = []
    fallback_tokens: list[str] = []
    for ent in entries:
        bt = f"{ent['base_t']}{ent['prime']}"
        bf = f"{ent['base_f']}{ent['prime']}"
        if ent["sub_t"]:
            sub_joined_t = " ".join(ent["sub_t"]).strip()
            sub_joined_f = "".join(ent["sub_f"]).strip()
            bt = f"{bt}_({sub_joined_t})"
            bf = f"{bf}_{sub_joined_f}"
        if ent["sup_t"]:
            sup_joined_t = " ".join(ent["sup_t"]).strip()
            sup_joined_f = "".join(ent["sup_f"]).strip()
            bt = f"{bt}^({sup_joined_t})"
            bf = f"{bf}^{sup_joined_f}"
        typst_tokens.append(bt)
        fallback_tokens.append(bf)

    typst_expr = re.sub(r"\s+", " ", " ".join(typst_tokens)).strip()
    fallback_expr = re.sub(r"\s+", " ", " ".join(fallback_tokens)).strip()
    return typst_expr, fallback_expr


def _render_inline_math_crop(
    page: fitz.Page,
    bbox: list[float],
    base_y: float,
    assets_dir: Path,
    crop_name: str,
    dpi: int = 300,
    display_list: fitz.DisplayList | None = None,
) -> tuple[str, int, int, float] | None:
    """Render a tight 300-DPI inline math crop and return `(path, px_w, px_h, baseline_ratio)` or `None`."""
    rot = int(getattr(page, "rotation", 0) or 0) % 360
    if rot != 0:
        cropbox = page.cropbox
        page_rect = fitz.Rect(0.0, 0.0, float(cropbox.width), float(cropbox.height))
    else:
        page_rect = page.rect
    bx0, by0, bx1, by1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    clip = fitz.Rect(
        max(float(page_rect.x0), bx0 - 1.5),
        max(float(page_rect.y0), by0 - 1.2),
        min(float(page_rect.x1), bx1 + 1.5),
        min(float(page_rect.y1), by1 + 1.2),
    )
    if clip.is_empty or clip.width < 0.5 or clip.height < 0.5:
        logger.warning("Skipping degenerate inline math clip rect %s for %s", clip, crop_name)
        return None
    assets_dir.mkdir(parents=True, exist_ok=True)
    if display_list is not None:
        scale = float(dpi) / 72.0
        pix = display_list.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, alpha=False)
    else:
        pix = page.get_pixmap(clip=clip, dpi=dpi, alpha=False)
    if pix.width <= 0 or pix.height <= 0:
        logger.warning("Empty pixmap (%dx%d) for inline math %s", pix.width, pix.height, crop_name)
        return None
    out_path = assets_dir / f"{crop_name}.png"
    pix.save(str(out_path))
    clip_h = max(1.0, float(clip.y1) - float(clip.y0))
    baseline_ratio = max(0.08, min(0.48, (float(clip.y1) - base_y) / clip_h))
    return str(out_path), pix.width, pix.height, round(baseline_ratio, 3)


def _extract_nearby_page_spans(
    page: fitz.Page | None,
    display_list: fitz.DisplayList | None,
    clip_rect: fitz.Rect,
) -> list[dict[str, Any]]:
    """Extract non-empty PyMuPDF span dicts within `clip_rect` clamped to `page.rect`."""
    if page is None:
        return []
    try:
        clip = fitz.Rect(clip_rect) & page.rect
    except Exception:
        return []
    if clip.is_empty or clip.width <= 0.0 or clip.height <= 0.0:
        return []
    dict_data: dict[str, Any] | None = None
    if display_list is not None:
        try:
            dict_data = display_list.get_textpage(clip=clip).extractDICT()
        except Exception:
            dict_data = None
    if dict_data is None:
        try:
            dict_data = page.get_text("dict", clip=clip)
        except Exception:
            return []
    spans_out: list[dict[str, Any]] = []
    for blk in dict_data.get("blocks", []):
        if blk.get("type", 0) != 0:
            continue
        for ln in blk.get("lines", []):
            for sp in ln.get("spans", []):
                if str(sp.get("text", "")):
                    spans_out.append(sp)
    return spans_out


def extract_inline_math_for_block(
    block_dict: dict[str, Any],
    *,
    page: fitz.Page,
    assets_dir: Path,
    block_id: str,
    body_font_size: float,
    page_drawings: list[dict[str, Any]] | None,
    imath_counter: list[int],
    prefiltered_hbars: list[dict[str, Any]] | None = None,
    display_list: fitz.DisplayList | None = None,
    preserve_list_newlines: bool = False,
    allow_image_crop: bool = False,
) -> tuple[str, list[dict[str, Any]]] | None:
    """Reconstruct visual lines of a prose block and replace inline math runs with `[[IMATH_NNN]]`.

    Returns `(tokenized_text, inline_math_entries)` if any protected inline math tokens were
    produced, or `None` if the block contains no nontrivial inline math.
    """
    all_spans: list[dict[str, Any]] = []
    for ln in block_dict.get("lines", []):
        for sp in ln.get("spans", []):
            if str(sp.get("text", "")):
                all_spans.append(sp)
    if not all_spans:
        return None

    hbars = prefiltered_hbars if prefiltered_hbars is not None else filter_fraction_bar_drawings(page_drawings)

    # Quick exit if block has zero math fonts, zero math Unicode chars, zero math-bold vectors,
    # and zero sub/superscript size drops.
    block_has_math_font = any(_MATH_FONT_RE.search(str(sp.get("font", ""))) for sp in all_spans)
    legacy_has_signal = block_has_math_font
    if not legacy_has_signal:
        for sp in all_spans:
            st = str(sp.get("text", "")).strip()
            if not st:
                continue
            fn = str(sp.get("font", ""))
            sz = float(sp.get("size", body_font_size) or body_font_size)
            if (
                _is_bold_vector_token(st, fn, block_has_math_font=block_has_math_font)
                or st in _ACCENT_CHARS
                or (sz <= body_font_size * 0.85 and len(st) <= 6)
                or any(_is_math_unicode_char(c) for c in st)
            ):
                legacy_has_signal = True
                break
    has_c1_potential = False
    for _sp_i, _sp_b in enumerate(all_spans):
        _st_b = str(_sp_b.get("text", "")).rstrip()
        if not _st_b or not _st_b[-1].isalpha():
            continue
        if not has_font_name_italic_evidence(str(_sp_b.get("font", ""))):
            continue
        for _sp_j in range(_sp_i + 1, min(len(all_spans), _sp_i + 3)):
            _nxt_t = str(all_spans[_sp_j].get("text", "")).strip()
            _nxt_sz = float(all_spans[_sp_j].get("size", body_font_size) or body_font_size)
            if _nxt_t and _nxt_sz <= body_font_size * SCRIPT_SIZE_RATIO_MAX and len(_nxt_t) <= 8:
                has_c1_potential = True
                break
        if has_c1_potential:
            break
    if not (legacy_has_signal or has_c1_potential):
        return None

    # Step 1: Cluster spans into visual prose lines by main-text baseline `origin_y`
    main_spans = [
        sp for sp in all_spans
        if str(sp.get("text", "")).strip()
        and float(sp.get("size", body_font_size) or body_font_size) >= body_font_size * 0.86
        and not _LARGE_OP_FONT_RE.search(str(sp.get("font", "")))
        and str(sp.get("text", "")).strip() not in _ACCENT_CHARS
    ]
    if not main_spans:
        return None

    def _span_oy(sp: dict[str, Any]) -> float:
        orig = sp.get("origin")
        return float(orig[1]) if (orig and len(orig) >= 2) else float(sp["bbox"][3])

    # Build baseline bands from main-size spans sorted by y
    base_ys: list[float] = []
    for sp in sorted(main_spans, key=_span_oy):
        oy = _span_oy(sp)
        if not base_ys or abs(oy - base_ys[-1]) > body_font_size * 0.55:
            base_ys.append(oy)
        else:
            # Refine running baseline with non-math prose spans preferentially
            if not _MATH_FONT_RE.search(str(sp.get("font", ""))):
                base_ys[-1] = (base_ys[-1] * 0.7) + (oy * 0.3)

    # Assign every span to its nearest visual line baseline
    visual_lines: list[list[dict[str, Any]]] = [[] for _ in base_ys]
    for sp in all_spans:
        sb = sp.get("bbox")
        if not sb or len(sb) != 4:
            continue
        cy = (float(sb[1]) + float(sb[3])) / 2.0
        oy = _span_oy(sp)
        fn = str(sp.get("font", ""))
        sz = float(sp.get("size", body_font_size) or body_font_size)
        if _LARGE_OP_FONT_RE.search(fn):
            # TeX CMEX large ops (like inline \sum) have their top near the line's cap-height and
            # extend downward; align via bbox vertical center + 0.15*body_sz to the line's baseline.
            ref_y = cy + body_font_size * 0.15
        elif sz >= body_font_size * 0.86:
            ref_y = oy
        else:
            ref_y = cy + body_font_size * 0.25
        best_li = min(range(len(base_ys)), key=lambda li: abs(base_ys[li] - ref_y))
        visual_lines[best_li].append(sp)

    inline_entries: list[dict[str, Any]] = []
    rendered_lines: list[str] = []
    prior_line_trailing_hyphen = False

    for li, v_spans in enumerate(visual_lines):
        if not v_spans:
            continue
        base_y = base_ys[li]
        v_spans = [dict(sp) for sp in v_spans]
        v_spans.sort(key=lambda sp: (float(sp["bbox"][0]), float(sp["bbox"][1])))

        # Stage 16 C1 publisher-italic variable+script line analysis + dual-script/fraction safeguards
        line_prior_hyphen = prior_line_trailing_hyphen
        c1_line = analyze_line_publisher_italic_c1(
            v_spans,
            all_spans=all_spans,
            hbars=hbars,
            base_y=base_y,
            body_font_size=body_font_size,
            prior_line_trailing_hyphen=line_prior_hyphen,
            math_font_re=_MATH_FONT_RE,
        )
        # Lazy page-clip safeguard: when C1 sees candidate(s), check surrounding page spans
        # so split-block dual scripts (e.g. A_k^T) and split display-fraction denominators fail closed.
        if c1_line.seeded_runs and page is not None:
            pad_x = max(30.0, 3.0 * body_font_size)
            pad_y = max(24.0, 2.5 * body_font_size)
            ux0 = min(t.run_bbox[0] for t in c1_line.seeded_runs) - pad_x
            uy0 = min(t.run_bbox[1] for t in c1_line.seeded_runs) - pad_y
            ux1 = max(t.run_bbox[2] for t in c1_line.seeded_runs) + pad_x
            uy1 = max(t.run_bbox[3] for t in c1_line.seeded_runs) + pad_y
            nearby_spans = _extract_nearby_page_spans(
                page, display_list, fitz.Rect(ux0, uy0, ux1, uy1)
            )
            if nearby_spans:
                c1_line = analyze_line_publisher_italic_c1(
                    v_spans,
                    all_spans=[*all_spans, *nearby_spans],
                    hbars=hbars,
                    base_y=base_y,
                    body_font_size=body_font_size,
                    prior_line_trailing_hyphen=line_prior_hyphen,
                    math_font_re=_MATH_FONT_RE,
                )
        prior_line_trailing_hyphen = False
        for _tail_cand in reversed(v_spans):
            _t_txt = str(_tail_cand.get("text", "")).rstrip()
            if not _t_txt:
                continue
            if _t_txt.endswith(("-", "\u2010", "\u00ad")) and not _MATH_FONT_RE.search(str(_tail_cand.get("font", ""))):
                prior_line_trailing_hyphen = True
            break

        # Classify spans on this visual line as math / connector / prose
        n_sp = len(v_spans)
        if legacy_has_signal:
            is_math = [_is_math_span_token(sp, base_y, body_font_size) for sp in v_spans]
        else:
            is_math = [False] * n_sp
        is_conn = [_is_math_connector_span(sp) for sp in v_spans]

        # Build contiguous math runs: start at math span (or function name like "max(" directly before math),
        # extend across math spans and short connectors when followed by another math span or closing bracket.
        runs: list[tuple[int, int]] = []  # (start_idx, end_idx_exclusive)
        idx = 0
        while idx < n_sp:
            # Allow a math function prefix like "max(0," or "sum(" or "diag(" immediately before a math span
            start_as_func = False
            if (not is_math[idx]) and is_conn[idx] and str(v_spans[idx].get("text", "")).strip():
                st_clean = str(v_spans[idx].get("text", "")).strip()
                if re.search(r"(?:max|min|sum|diag|sin|cos|log|exp|activation|target)\s*\(", st_clean, re.IGNORECASE) or st_clean in ("(", "[", "|"):
                    if idx + 1 < n_sp and is_math[idx + 1] and (float(v_spans[idx + 1]["bbox"][0]) - float(v_spans[idx]["bbox"][2])) <= 12.0:
                        start_as_func = True

            if not (is_math[idx] or start_as_func):
                idx += 1
                continue

            start = idx
            end = idx + 1
            while end < n_sp:
                if is_math[end]:
                    end += 1
                    continue
                if is_conn[end]:
                    # Look ahead past whitespace/connectors to see if another math span follows tightly
                    la = end
                    while la < n_sp and is_conn[la] and not is_math[la]:
                        # Stop lookahead on large horizontal gap
                        if la > end and (float(v_spans[la]["bbox"][0]) - float(v_spans[la - 1]["bbox"][2])) > 14.0:
                            break
                        la += 1
                    if la < n_sp and is_math[la] and (float(v_spans[la]["bbox"][0]) - float(v_spans[end - 1]["bbox"][2])) <= 28.0:
                        end = la + 1
                        continue
                    # Also include immediately trailing closing paren/bracket/digit belonging to the formula
                    st_e = str(v_spans[end].get("text", "")).strip()
                    if st_e and re.fullmatch(r"[\)\]\}\|0-9]+", st_e) and (float(v_spans[end]["bbox"][0]) - float(v_spans[end - 1]["bbox"][2])) <= 6.0:
                        end += 1
                        continue
                break

            # Trim trailing/leading pure whitespace, dangling punctuation, or unmatched outer parens/brackets
            while start < end and not str(v_spans[start].get("text", "")).strip():
                start += 1
            while end > start and (
                not str(v_spans[end - 1].get("text", "")).strip()
                or str(v_spans[end - 1].get("text", "")).strip() in (",", ".", ";", ":")
            ):
                end -= 1
            # Trim unmatched trailing ')' or ']' belonging to surrounding English prose parentheticals
            while end > start:
                tail_s = str(v_spans[end - 1].get("text", "")).strip()
                if tail_s in (")", "]", "}", ").", "),"):
                    inner = "".join(str(v_spans[m].get("text", "")) for m in range(start, end))
                    if (tail_s.startswith(")") and inner.count(")") > inner.count("(")) or (
                        tail_s.startswith("]") and inner.count("]") > inner.count("[")
                    ) or (tail_s.startswith("}") and inner.count("}") > inner.count("{")):
                        end -= 1
                        continue
                break
            while start < end:
                head_s = str(v_spans[start].get("text", "")).strip()
                if head_s in ("(", "[", "{"):
                    inner = "".join(str(v_spans[m].get("text", "")) for m in range(start, end))
                    if (head_s == "(" and inner.count("(") > inner.count(")")) or (
                        head_s == "[" and inner.count("[") > inner.count("]")
                    ) or (head_s == "{" and inner.count("{") > inner.count("}")):
                        start += 1
                        continue
                break

            if end > start and any(is_math[k] for k in range(start, end)):
                # Split at any unclosed standalone opening paren/bracket inside the run
                # (e.g. `m × n (m = |f|` before `and n = |x|)` across a line wrap).
                depth_stack: list[tuple[str, int, bool]] = []  # (open_ch, span_idx, is_standalone)
                for pos in range(start, end):
                    raw_p = str(v_spans[pos].get("text", ""))
                    pt = raw_p.strip()
                    is_standalone = pt in ("(", "[", "{")
                    for ch in raw_p:
                        if ch in ("(", "[", "{"):
                            depth_stack.append((ch, pos, is_standalone))
                        elif ch in (")", "]", "}"):
                            match_o = {")": "(", "]": "[", "}": "{"}[ch]
                            for si in range(len(depth_stack) - 1, -1, -1):
                                if depth_stack[si][0] == match_o:
                                    depth_stack.pop(si)
                                    break
                unclosed_standalone = [item for item in depth_stack if item[2]]
                next_closes = False
                if unclosed_standalone and end < n_sp:
                    nxt_lead = str(v_spans[end].get("text", "")).lstrip(" ")
                    need_close = {"(": ")", "[": "]", "{": "}"}[unclosed_standalone[0][0]]
                    if nxt_lead.startswith(need_close) and (float(v_spans[end]["bbox"][0]) - float(v_spans[end - 1]["bbox"][2])) <= 10.0:
                        next_closes = True
                def _append_valid_run(a: int, b: int) -> None:
                    has_mf = any(
                        _MATH_FONT_RE.search(str(v_spans[m].get("font", "")))
                        for m in range(a, b)
                    )
                    if not has_mf:
                        run_raw = "".join(str(v_spans[m].get("text", "")) for m in range(a, b)).strip()
                        if run_raw in {"·", "•", "|", "—", "–", "-", "/"}:
                            return
                        if _count_prose_words(run_raw) >= 2:
                            return
                    runs.append((a, b))

                if unclosed_standalone and not next_closes:
                    split_pos = unclosed_standalone[0][1]
                    if split_pos > start and any(is_math[k] for k in range(start, split_pos)):
                        _append_valid_run(start, split_pos)
                    if split_pos + 1 < end and any(is_math[k] for k in range(split_pos + 1, end)):
                        _append_valid_run(split_pos + 1, end)
                else:
                    _append_valid_run(start, end)
            idx = max(end, idx + 1)

        # Filter isolated Guard C suppressed non-math orphan runs post-`runs`
        # (after `_append_valid_run` has already dropped contiguous prose runs).
        if c1_line.suppressed_nonmath_script_indices and runs:
            kept_runs: list[tuple[int, int]] = []
            for rs, re_ in runs:
                non_ws_indices = [i for i in range(rs, re_) if str(v_spans[i].get("text", "")).strip()]
                if non_ws_indices and all(
                    i in c1_line.suppressed_nonmath_script_indices
                    and not _MATH_FONT_RE.search(str(v_spans[i].get("font", "")))
                    and not _is_bold_vector_token(
                        str(v_spans[i].get("text", "")).strip(),
                        str(v_spans[i].get("font", "")),
                        block_has_math_font=block_has_math_font,
                    )
                    and str(v_spans[i].get("text", "")).strip() not in _ACCENT_CHARS
                    and not any(_is_math_unicode_char(c) for c in str(v_spans[i].get("text", "")).strip())
                    and str(v_spans[i].get("text", "")).strip()[0] not in C5A_SIGN_CHARS
                    for i in non_ws_indices
                ):
                    continue
                kept_runs.append((rs, re_))
            runs = kept_runs

        # Reconcile Stage 16 C1 seeded runs without overriding enclosing math runs
        c1_run_map: dict[int, C1SeededTerm] = {}
        if c1_line.seeded_runs:
            new_runs = list(runs)
            for term in c1_line.seeded_runs:
                term_indices = set(range(term.base_idx, term.end_idx))
                overlapping = [
                    (ri, rs, re_)
                    for ri, (rs, re_) in enumerate(new_runs)
                    if set(range(rs, re_)) & term_indices
                ]
                owned_by_math_run = False
                drop_run_indices: list[int] = []
                for ri, rs, re_ in overlapping:
                    ov_set = set(range(rs, re_))
                    if term.base_idx in ov_set or not ov_set.issubset(set(term.script_indices)):
                        owned_by_math_run = True
                        break
                    for m_idx in range(rs, re_):
                        m_sp = v_spans[m_idx]
                        m_fn = str(m_sp.get("font", ""))
                        m_st = str(m_sp.get("text", "")).strip()
                        if (
                            _MATH_FONT_RE.search(m_fn)
                            or any(_is_math_unicode_char(c) for c in m_st)
                            or (m_st and m_st[0] in C5A_SIGN_CHARS)
                        ):
                            owned_by_math_run = True
                            break
                    if owned_by_math_run:
                        break
                    drop_run_indices.append(ri)
                if owned_by_math_run:
                    continue
                for ri in sorted(drop_run_indices, reverse=True):
                    new_runs.pop(ri)
                new_runs.append((term.base_idx, term.end_idx))
                c1_run_map[term.base_idx] = term
            new_runs.sort(key=lambda pair: pair[0])
            runs = new_runs

        # Emit line text replacing nontrivial math runs with [[IMATH_NNN]]
        run_starts = {s: e for s, e in runs}
        run_starts_end_indices = {e - 1 for _, e in runs if e > 0}
        line_out: list[str] = []
        prev_end_x1: float | None = None
        k = 0
        while k < n_sp:
            if k in run_starts:
                r_end = run_starts[k]
                c1_term = c1_run_map.get(k)
                if c1_term is not None:
                    rx0, _, rx1, _ = c1_term.run_bbox
                    need_gap_ws = (
                        prev_end_x1 is not None
                        and (rx0 - prev_end_x1) >= 1.8
                        and line_out
                        and not line_out[-1].endswith((" ", "(", "[", "{"))
                    )
                    lead_p = c1_term.base_lead_prefix
                    lead_ws = "" if lead_p else (" " if need_gap_ws else "")
                    trail_ws = " " if c1_term.tail_ws else ""
                    imath_counter[0] += 1
                    tok = f"[[IMATH_{imath_counter[0]:03d}]]"
                    entry: dict[str, Any] = {
                        "token": tok,
                        "use_image": False,
                        "typst": c1_term.typst_expr,
                        "fallback_text": c1_term.fallback_text,
                        "c1_guard": c1_term.to_metadata(),
                    }
                    set_math_status(
                        entry,
                        MathStatus.NATIVE_UNVERIFIED,
                        requires_verification=True,
                    )
                    inline_entries.append(entry)
                    line_out.append(f"{lead_ws}{lead_p}{tok}{trail_ws}")
                    prev_end_x1 = rx1
                    k = r_end
                    continue
                run_sp = [dict(sp) for sp in v_spans[k:r_end]]

                # (0) Pre-run numeric-base peel for standalone signed exponents (`10⁻⁶`, `10⁻¹⁵`)
                # where regular-font digits immediately precede a raised small-size C5a sign
                # (allowing an intervening MuPDF-synthesized whitespace span within 4.0pt).
                if (
                    k > 0
                    and line_out
                    and run_sp
                ):
                    r0_txt = str(run_sp[0].get("text", "")).lstrip()
                    r0_sz = float(run_sp[0].get("size", body_font_size) or body_font_size)
                    r0_oy = _span_oy(run_sp[0])
                    prev_idx = k - 1
                    ws_count = 0
                    while prev_idx >= 0 and not str(v_spans[prev_idx].get("text", "")).strip():
                        ws_count += 1
                        prev_idx -= 1
                    if (
                        prev_idx >= 0
                        and prev_idx not in run_starts_end_indices
                        and len(line_out) > ws_count
                    ):
                        prev_sp = v_spans[prev_idx]
                        gap_prev = float(run_sp[0]["bbox"][0]) - float(prev_sp["bbox"][2])
                        if (
                            r0_txt
                            and r0_txt[0] in C5A_SIGN_CHARS
                            and r0_sz <= body_font_size * 0.88
                            and (base_y - r0_oy) > 0.03 * body_font_size
                            and -1.5 <= gap_prev <= 4.0
                        ):
                            prev_raw = str(prev_sp.get("text", ""))
                            m_base = re.match(r"^(.*?)(\d+(?:\.\d+)?)$", prev_raw)
                            if m_base and (not m_base.group(1) or not m_base.group(1)[-1].isalpha()):
                                prefix_part, base_num = m_base.group(1), m_base.group(2)
                                lo_idx = len(line_out) - 1 - ws_count
                                tail_out = line_out[lo_idx]
                                if tail_out.endswith(base_num):
                                    prefix_out = tail_out[: len(tail_out) - len(base_num)]
                                    if (not prefix_out) or (not prefix_out[-1].isalpha()):
                                        line_out[lo_idx] = prefix_out
                                        for _ in range(ws_count):
                                            line_out.pop()
                                        pb = list(prev_sp["bbox"])
                                        split_frac = len(prefix_part) / max(1, len(prev_raw))
                                        split_x = float(pb[0]) + (float(pb[2]) - float(pb[0])) * split_frac
                                        base_sp = dict(prev_sp)
                                        base_sp["text"] = base_num
                                        base_sp["bbox"] = [split_x, pb[1], pb[2], pb[3]]
                                        prev_sp["text"] = prefix_part
                                        prev_sp["bbox"] = [pb[0], pb[1], split_x, pb[3]]
                                        run_sp.insert(0, base_sp)

                # (1) If run ends on a binary/relational operator and next span starts with a numeric
                # operand (e.g. `z ≤` + `0,` or `= ` + `1.`), peel the numeric operand into `run_sp`.
                if r_end < n_sp and (r_end not in run_starts):
                    last_txt = str(run_sp[-1].get("text", "")).strip()
                    if last_txt and re.search(r"(?:[=<>≤≥≠≈+\-−×·⊗⊘⊕]|<=|>=|!=)$", last_txt):
                        nxt_sp = v_spans[r_end]
                        nxt_txt = str(nxt_sp.get("text", ""))
                        if (float(nxt_sp["bbox"][0]) - float(run_sp[-1]["bbox"][2])) <= 10.0:
                            m_num = re.match(r"^(\s*\d+(?:\.\d+)?)(.*)$", nxt_txt, re.DOTALL)
                            if m_num:
                                num_part, rest_part = m_num.group(1), m_num.group(2)
                                if num_part.strip():
                                    peeled = dict(nxt_sp)
                                    peeled["text"] = num_part
                                    nb = list(nxt_sp["bbox"])
                                    frac = len(num_part) / max(1, len(nxt_txt))
                                    split_x = float(nb[0]) + (float(nb[2]) - float(nb[0])) * frac
                                    peeled["bbox"] = [nb[0], nb[1], split_x, nb[3]]
                                    run_sp.append(peeled)
                                    nxt_sp["text"] = rest_part
                                    nxt_sp["bbox"] = [split_x, nb[1], nb[2], nb[3]]

                # (2) Balance unclosed open delimiters `(`, `[`, `{` by peeling matching closing
                # delimiters off the front of immediately adjacent span(s) (e.g. `),` / `).` / `]:`).
                _pairs = (("(", ")"), ("[", "]"), ("{", "}"))
                for _ in range(6):
                    joined_now = "".join(str(sp.get("text", "")) for sp in run_sp)
                    needed = {
                        c: joined_now.count(o) - joined_now.count(c)
                        for o, c in _pairs
                    }
                    if not any(v > 0 for v in needed.values()):
                        break
                    # Advance across emptied boundary spans ONLY if not crossing into another math run
                    probe = r_end
                    while probe < n_sp and (probe not in run_starts) and not str(v_spans[probe].get("text", "")):
                        probe += 1
                    if probe >= n_sp or (probe in run_starts):
                        break
                    nxt_sp = v_spans[probe]
                    nxt_txt = str(nxt_sp.get("text", ""))
                    gap_x = float(nxt_sp["bbox"][0]) - max(float(sp["bbox"][2]) for sp in run_sp)
                    if gap_x > 10.0:
                        break
                    # Check if next span begins with (optional space +) a needed closing delimiter
                    stripped_lead = nxt_txt.lstrip(" ")
                    lead_sp_len = len(nxt_txt) - len(stripped_lead)
                    if not stripped_lead or needed.get(stripped_lead[0], 0) <= 0:
                        break
                    peel_len = lead_sp_len + 1
                    peel_text = nxt_txt[:peel_len]
                    rest_text = nxt_txt[peel_len:]
                    nb = list(nxt_sp["bbox"])
                    frac = peel_len / max(1, len(nxt_txt))
                    split_x = float(nb[0]) + (float(nb[2]) - float(nb[0])) * frac
                    peeled = dict(nxt_sp)
                    peeled["text"] = peel_text
                    peeled["bbox"] = [nb[0], nb[1], split_x, nb[3]]
                    run_sp.append(peeled)
                    nxt_sp["text"] = rest_text
                    nxt_sp["bbox"] = [split_x, nb[1], nb[2], nb[3]]

                # (3) Strip any remaining excess unmatched closing delimiters from the tail of `run_sp`
                # (proportionally shrinking `bbox` so 2D crops don't duplicate stripped delimiters).
                lead_prose_prefix = ""
                trail_prose_suffix = ""
                popped_lead_ws = ""
                popped_trail_ws = ""
                for _ in range(6):
                    joined_now = "".join(str(sp.get("text", "")) for sp in run_sp)
                    excess_close = {
                        c: joined_now.count(c) - joined_now.count(o)
                        for o, c in _pairs
                    }
                    if not any(v > 0 for v in excess_close.values()):
                        break
                    last_sp = run_sp[-1]
                    last_txt = str(last_sp.get("text", ""))
                    rstripped = last_txt.rstrip(" ")
                    if not rstripped or excess_close.get(rstripped[-1], 0) <= 0:
                        break
                    trail_ch = rstripped[-1]
                    trail_ws_part = last_txt[len(rstripped):]
                    new_txt = rstripped[:-1] + trail_ws_part
                    lb = list(last_sp["bbox"])
                    if new_txt.strip() and len(last_txt) > 1:
                        keep_frac = max(0.1, (len(rstripped) - 1) / len(last_txt))
                        lb[2] = float(lb[0]) + (float(lb[2]) - float(lb[0])) * keep_frac
                        last_sp["bbox"] = lb
                    last_sp["text"] = new_txt
                    trail_prose_suffix = trail_ch + trail_prose_suffix
                    if not str(last_sp["text"]).strip():
                        popped_trail_ws = trail_ws_part + popped_trail_ws
                        run_sp.pop()
                    if not run_sp:
                        break

                for _ in range(6):
                    if not run_sp:
                        break
                    joined_now = "".join(str(sp.get("text", "")) for sp in run_sp)
                    excess_open = {
                        o: joined_now.count(o) - joined_now.count(c)
                        for o, c in _pairs
                    }
                    if not any(v > 0 for v in excess_open.values()):
                        break
                    first_sp = run_sp[0]
                    first_txt = str(first_sp.get("text", ""))
                    lstripped = first_txt.lstrip(" ")
                    if not lstripped or excess_open.get(lstripped[0], 0) <= 0:
                        break
                    open_ch = lstripped[0]
                    lead_ws_part = first_txt[:len(first_txt) - len(lstripped)]
                    new_txt = lead_ws_part + lstripped[1:]
                    fb = list(first_sp["bbox"])
                    if new_txt.strip() and len(first_txt) > 1:
                        drop_frac = min(0.9, (len(lead_ws_part) + 1) / len(first_txt))
                        fb[0] = float(fb[0]) + (float(fb[2]) - float(fb[0])) * drop_frac
                        first_sp["bbox"] = fb
                    first_sp["text"] = new_txt
                    lead_prose_prefix += open_ch
                    if not str(first_sp["text"]).strip():
                        popped_lead_ws += lead_ws_part
                        run_sp.pop(0)

                if not run_sp or not any(_is_math_span_token(sp, base_y, body_font_size) for sp in run_sp):
                    line_out.append(
                        popped_lead_ws
                        + lead_prose_prefix
                        + "".join(str(sp.get("text", "")) for sp in run_sp)
                        + trail_prose_suffix
                        + popped_trail_ws
                    )
                    k = r_end
                    continue

                rx0 = min(float(sp["bbox"][0]) for sp in run_sp)
                ry0 = min(float(sp["bbox"][1]) for sp in run_sp)
                rx1 = max(float(sp["bbox"][2]) for sp in run_sp)
                ry1 = max(float(sp["bbox"][3]) for sp in run_sp)
                r_bbox = [rx0, ry0, rx1, ry1]

                need_gap_ws = (
                    prev_end_x1 is not None
                    and (rx0 - prev_end_x1) >= 1.8
                    and line_out
                    and not line_out[-1].endswith((" ", "(", "[", "{"))
                )
                lead_ws = " " if (popped_lead_ws or str(run_sp[0].get("text", "")).startswith(" ") or need_gap_ws) else ""
                trail_ws = " " if (popped_trail_ws or (str(run_sp[-1].get("text", "")).endswith(" ") and not trail_prose_suffix)) else ""

                # Check if this run is nontrivial enough to protect as [[IMATH_NNN]]
                has_bold_vec = any(
                    _is_bold_vector_token(str(sp.get("text", "")), str(sp.get("font", "")), block_has_math_font=block_has_math_font)
                    for sp in run_sp
                )
                has_accent = any(str(sp.get("text", "")).strip() in _ACCENT_CHARS for sp in run_sp)
                has_script = any(
                    float(sp.get("size", body_font_size) or body_font_size) <= body_font_size * 0.88
                    and abs(_span_oy(sp) - base_y) >= 1.3
                    for sp in run_sp
                )
                raw_joined = "".join(str(sp.get("text", "")) for sp in run_sp).strip()
                has_special_op = bool(re.search(r"[⊗⊘⊕·×−≤≥≠≈≡⇒→∂∇∑∏∫∞±∈⃗⃝′=]", raw_joined))
                has_func_call = bool(re.search(r"[A-Za-z]\([^)]+\)", raw_joined))
                has_greek = any(0x0370 <= ord(c) <= 0x03FF for c in raw_joined)
                # Only scan prefiltered horizontal fraction bars when run already has math signal
                has_2d = _run_has_2d_stacking(run_sp, r_bbox, body_font_size, hbars)

                is_nontrivial = (
                    has_2d or has_bold_vec or has_accent or has_script or has_special_op or has_func_call or has_greek
                )

                if is_nontrivial:
                    imath_counter[0] += 1
                    tok = f"[[IMATH_{imath_counter[0]:03d}]]"
                    c5a_res = check_spans_c5a_with_2d_decomposition(
                        run_sp,
                        hbars=hbars,
                        body_font_size=body_font_size,
                        page=page,
                        line_context_spans=v_spans,
                        block_id=block_id,
                        structural_context_kind="STANDALONE_INLINE",
                    )
                    if c5a_res.intercepted:
                        # OD-4 Option B: never emit unverified/corrupted native Typst; preserve source via 300 DPI crop
                        _, fallback_txt = _compile_1d_run_to_typst(run_sp, base_y, body_font_size)
                        typst_expr = ""
                        crop_res = None
                        if page is not None and assets_dir is not None:
                            crop_name = f"imath_{block_id}_{imath_counter[0]:03d}"
                            crop_res = _render_inline_math_crop(
                                page=page,
                                bbox=r_bbox,
                                base_y=base_y,
                                assets_dir=assets_dir,
                                crop_name=crop_name,
                                dpi=300,
                                display_list=display_list,
                            )
                        c5a_meta = c5a_res.to_metadata()
                        c5a_reason = f"c5a_ambiguous:{c5a_res.reason or 'signed_exponent_fail_closed'}"
                        if crop_res is not None:
                            img_path, px_w, px_h, b_ratio = crop_res
                            entry = {
                                "token": tok,
                                "use_image": True,
                                "asset_path": img_path,
                                "width": px_w,
                                "height": px_h,
                                "dpi": 300,
                                "baseline_ratio": b_ratio,
                                "bbox": [round(float(c), 2) for c in r_bbox],
                                "typst": "",
                                "fallback_text": fallback_txt or raw_joined,
                                "c5a_guard": c5a_meta,
                            }
                            set_math_status(
                                entry,
                                MathStatus.RASTER_FALLBACK,
                                reason=c5a_reason,
                                requires_verification=True,
                            )
                        else:
                            entry = {
                                "token": tok,
                                "use_image": False,
                                "typst": "",
                                "fallback_text": fallback_txt or raw_joined,
                                "c5a_guard": c5a_meta,
                            }
                            set_math_status(
                                entry,
                                MathStatus.RECONSTRUCTION_FAILED,
                                reason=c5a_reason,
                                requires_verification=True,
                            )
                        inline_entries.append(entry)
                        line_out.append(
                            f"{lead_ws}{lead_prose_prefix}{tok}{trail_prose_suffix}"
                            + (popped_trail_ws if trail_prose_suffix else trail_ws)
                        )
                        prev_end_x1 = rx1
                        k = r_end
                        continue

                    if has_2d and not allow_image_crop:
                        typst_expr, fallback_txt = reconstruct_spans_to_typst_math(
                            run_sp,
                            hbars=hbars,
                            base_y=base_y,
                            body_font_size=body_font_size,
                            is_display=False,
                            page=page,
                            region_bbox=r_bbox,
                            line_context_spans=v_spans,
                            block_id=block_id,
                        )
                        crop_res = None
                    else:
                        typst_expr, fallback_txt = _compile_1d_run_to_typst(run_sp, base_y, body_font_size)
                        crop_res = None
                        if has_2d and allow_image_crop:
                            crop_name = f"imath_{block_id}_{imath_counter[0]:03d}"
                            crop_res = _render_inline_math_crop(
                                page=page,
                                bbox=r_bbox,
                                base_y=base_y,
                                assets_dir=assets_dir,
                                crop_name=crop_name,
                                dpi=300,
                                display_list=display_list,
                            )
                    if typst_expr:
                        typst_expr = re.sub(
                            r"\u20d7\s*(bold\([A-Za-z0-9]+\)|[A-Za-z0-9]+)",
                            r"arrow(\1)",
                            typst_expr,
                        ).replace("\u20d7", "")
                    if crop_res is not None:
                        img_path, px_w, px_h, b_ratio = crop_res
                        entry: dict[str, Any] = {
                            "token": tok,
                            "use_image": True,
                            "asset_path": img_path,
                            "width": px_w,
                            "height": px_h,
                            "dpi": 300,
                            "baseline_ratio": b_ratio,
                            "bbox": [round(float(c), 2) for c in r_bbox],
                            "typst": typst_expr,
                            "fallback_text": fallback_txt or raw_joined,
                        }
                        set_math_status(
                            entry,
                            MathStatus.RASTER_FALLBACK,
                            reason="inline_math_raster_crop_fallback",
                            requires_verification=True,
                        )
                    else:
                        entry = {
                            "token": tok,
                            "use_image": False,
                            "typst": typst_expr,
                            "fallback_text": fallback_txt or raw_joined,
                        }
                        if typst_expr:
                            set_math_status(
                                entry,
                                MathStatus.NATIVE_UNVERIFIED,
                                requires_verification=True,
                            )
                        else:
                            set_math_status(
                                entry,
                                MathStatus.RECONSTRUCTION_FAILED,
                                reason="inline_math_reconstruction_empty",
                                requires_verification=True,
                            )
                    inline_entries.append(entry)
                    line_out.append(
                        f"{lead_ws}{lead_prose_prefix}{tok}{trail_prose_suffix}"
                        + (popped_trail_ws if trail_prose_suffix else trail_ws)
                    )
                else:
                    line_out.append(
                        lead_ws
                        + lead_prose_prefix
                        + "".join(str(sp.get("text", "")) for sp in run_sp)
                        + trail_prose_suffix
                        + (popped_trail_ws if trail_prose_suffix else trail_ws)
                    )
                prev_end_x1 = rx1
                k = r_end
            else:
                sp_cur = v_spans[k]
                cur_txt = str(sp_cur.get("text", ""))
                sx0 = float(sp_cur["bbox"][0])
                sx1 = float(sp_cur["bbox"][2])
                if (
                    prev_end_x1 is not None
                    and (sx0 - prev_end_x1) >= 1.8
                    and cur_txt
                    and not cur_txt.startswith((" ", ",", ".", ";", ":", "?", "!", ")", "]", "}"))
                    and line_out
                    and not line_out[-1].endswith((" ", "(", "[", "{"))
                ):
                    line_out.append(" ")
                line_out.append(cur_txt)
                if cur_txt.strip():
                    prev_end_x1 = sx1
                k += 1

        lt = re.sub(r"[ \t]+", " ", "".join(line_out)).strip()
        if lt:
            rendered_lines.append(lt)

    if not inline_entries:
        return None

    # Clean hyphenation across wrapped visual lines (and preserve list-item line breaks when requested)
    if preserve_list_newlines and len(rendered_lines) > 1:
        joined_nl: list[str] = []
        for lt in rendered_lines:
            if joined_nl and not _REBUILD_LIST_LINE_RE.match(lt):
                if joined_nl[-1].endswith("-") and not joined_nl[-1].endswith("--") and lt and lt[0].islower():
                    joined_nl[-1] = joined_nl[-1][:-1] + lt
                else:
                    joined_nl[-1] = joined_nl[-1] + " " + lt
            else:
                joined_nl.append(lt)
        final_text = "\n".join(re.sub(r"[ \t]+", " ", ln).strip() for ln in joined_nl if ln.strip())
    else:
        joined: list[str] = []
        for lt in rendered_lines:
            if joined and joined[-1].endswith("-") and not joined[-1].endswith("--") and lt and lt[0].islower():
                joined[-1] = joined[-1][:-1] + lt
            else:
                joined.append(lt)
        final_text = re.sub(r"[ \t]+", " ", " ".join(joined)).strip()
    # Normalize spaces cleanly around [[IMATH_NNN]] without gluing words
    final_text = re.sub(r"[ \t]+([,\.;:\?\!\)])", r"\1", final_text)
    return final_text, inline_entries


# ---------------------------------------------------------------------------
# Recursive 2D PDF Span + Vector Fraction Bar -> Native Typst Math Engine
# ---------------------------------------------------------------------------

_CMEX_OPEN_SQ = frozenset({"\x02", "\x14", '"', "h", "\uf8ee", "\uf8ef", "\uf8f0"})
_CMEX_CLOSE_SQ = frozenset({"\x03", "\x15", "#", "i", "\uf8f9", "\uf8fa", "\uf8fb"})
_CMEX_OPEN_PAREN = frozenset({"\x12"})
_CMEX_CLOSE_PAREN = frozenset({"\x13"})
_CMEX_CASES_BRACE = frozenset({"("})
_CMEX_BIG_OP: dict[str, tuple[str, str]] = {
    "P": ("sum", "∑"),
    "X": ("sum", "∑"),
    "E": ("sum", "∑"),
    "∑": ("sum", "∑"),
    "\u2211": ("sum", "∑"),
    "Q": ("product", "∏"),
    "Y": ("product", "∏"),
    "R": ("integral", "∫"),
    "Z": ("integral", "∫"),
}
_CMEX_MULTI_LEFT = frozenset({"\uf8ee", "\uf8ef", "\uf8f0"})
_CMEX_MULTI_RIGHT = frozenset({"\uf8f9", "\uf8fa", "\uf8fb"})
_DOTTED_ELLIPSIS_RE = re.compile(r"^\s*(?:\.\s*){3,}(,?)\s*$")


def _normalize_hbars_list(
    page_drawings: list[dict[str, Any]] | None,
) -> list[tuple[float, float, float]]:
    """Convert filtered horizontal drawing dicts into `(x0, y_mid, x1)` sorted narrowest-first."""
    if not page_drawings:
        return []
    bars: list[tuple[float, float, float]] = []
    for item in page_drawings:
        if isinstance(item, tuple) and len(item) == 3:
            bx0, by, bx1 = float(item[0]), float(item[1]), float(item[2])
        else:
            rect = item.get("rect")
            if rect is None:
                continue
            bx0, by0, bx1, by1 = float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)
            if (by1 - by0) > 2.2 or (bx1 - bx0) < 3.5:
                continue
            by = (by0 + by1) / 2.0
        if bx1 - bx0 >= 3.5:
            bars.append((bx0, by, bx1))
    # Sort narrowest first so nested inner fractions fold before outer structures
    bars.sort(key=lambda b: (b[2] - b[0], b[1], b[0]))
    return bars


def _split_and_prepare_raw_nodes(
    spans: list[dict[str, Any]],
    body_font_size: float,
) -> list[dict[str, Any]]:
    """Normalize raw PyMuPDF spans, split CMEX clusters, dedupe overprints, and attach accents."""
    raw_items: list[dict[str, Any]] = []
    for sp in spans:
        txt = str(sp.get("text", ""))
        if not txt or not txt.strip():
            continue
        sb = sp.get("bbox")
        if not sb or len(sb) != 4:
            continue
        x0, y0, x1, y1 = float(sb[0]), float(sb[1]), float(sb[2]), float(sb[3])
        fn = str(sp.get("font", ""))
        sz = float(sp.get("size", body_font_size) or body_font_size)
        orig = sp.get("origin")
        oy = float(orig[1]) if (orig and len(orig) >= 2) else y1

        if _LARGE_OP_FONT_RE.search(fn) and len(txt.strip()) > 1:
            chars = [c for c in txt if not c.isspace()]
            cw = max(1.0, (x1 - x0) / max(1, len(chars)))
            for ci, ch in enumerate(chars):
                cx0 = x0 + ci * cw
                cx1 = cx0 + cw
                raw_items.append(
                    {
                        "kind": "raw",
                        "x0": cx0,
                        "y0": y0,
                        "x1": cx1,
                        "y1": y1,
                        "cy": (y0 + y1) / 2.0,
                        "oy": oy,
                        "size": sz,
                        "font": fn,
                        "text": ch,
                        "accent": None,
                        "is_cmex": True,
                    }
                )
        else:
            if "\u20d7" in txt and txt.strip() != "\u20d7" and not _LARGE_OP_FONT_RE.search(fn):
                clean_ch = txt.replace("\u20d7", "")
                if clean_ch.strip():
                    raw_items.append(
                        {
                            "kind": "raw",
                            "x0": x0,
                            "y0": y0,
                            "x1": x1,
                            "y1": y1,
                            "cy": (y0 + y1) / 2.0,
                            "oy": oy,
                            "size": sz,
                            "font": fn,
                            "text": clean_ch,
                            "accent": "arrow",
                            "is_cmex": False,
                        }
                    )
                    continue
            raw_items.append(
                {
                    "kind": "raw",
                    "x0": x0,
                    "y0": y0,
                    "x1": x1,
                    "y1": y1,
                    "cy": (y0 + y1) / 2.0,
                    "oy": oy,
                    "size": sz,
                    "font": fn,
                    "text": txt,
                    "accent": None,
                    "is_cmex": bool(_LARGE_OP_FONT_RE.search(fn)),
                }
            )

    # Deduplicate overlapping TeX overprints
    raw_items.sort(key=lambda n: (round(n["y0"], 1), round(n["x0"], 1)))
    dedup: list[dict[str, Any]] = []
    for n in raw_items:
        nt = n["text"].strip()
        is_dup = False
        for prev in reversed(dedup[-6:]):
            if (
                prev["text"].strip() == nt
                and abs(prev["x0"] - n["x0"]) <= 1.8
                and abs(prev["y0"] - n["y0"]) <= 1.8
            ):
                is_dup = True
                break
        if not is_dup:
            dedup.append(n)

    # Merge CMSY combining negation slash `̸` with overlapping/adjacent `=`
    slash_indices: set[int] = set()
    for idx, n in enumerate(dedup):
        if n["text"].strip() == "\u0338":
            best_j = None
            best_d = float("inf")
            for j, m in enumerate(dedup):
                if idx == j or "=" not in m["text"]:
                    continue
                if abs(m["cy"] - n["cy"]) <= body_font_size * 0.7:
                    d = abs(((m["x0"] + m["x1"]) / 2.0) - ((n["x0"] + n["x1"]) / 2.0))
                    if d <= body_font_size * 1.2 and d < best_d:
                        best_d = d
                        best_j = j
            if best_j is not None:
                dedup[best_j]["text"] = dedup[best_j]["text"].replace("=", "≠", 1)
                slash_indices.add(idx)

    # Separate standalone accent spans (`⃗`, `ˆ`, `˜`, `¯`) and bind to their target character
    accents: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []
    for idx, n in enumerate(dedup):
        if idx in slash_indices:
            continue
        st = n["text"].strip()
        if (not n["is_cmex"]) and st in _ACCENT_CHARS and (n["x1"] - n["x0"]) <= body_font_size * 1.1:
            accents.append(n)
        else:
            nodes.append(n)

    for acc in accents:
        acc_cmd = _ACCENT_CHARS[acc["text"].strip()]
        acx = (acc["x0"] + acc["x1"]) / 2.0
        best_i: int | None = None
        best_score = float("inf")
        for i, tgt in enumerate(nodes):
            if tgt["is_cmex"]:
                continue
            ts_check = tgt["text"].strip()
            if not ts_check or not any(ch.isalnum() for ch in ts_check):
                continue
            if abs(tgt["cy"] - acc["cy"]) > body_font_size * 0.9:
                continue
            first_cx = tgt["x0"] + min(4.5, (tgt["x1"] - tgt["x0"]) / 2.0)
            if (tgt["x0"] - 2.0) <= acx <= (tgt["x1"] + 2.0):
                dist = abs(acx - first_cx)
            elif -1.5 <= (tgt["x0"] - acc["x1"]) <= 5.5:
                dist = abs(tgt["x0"] - acc["x1"]) + 0.5
            else:
                continue
            if dist < best_score:
                best_score = dist
                best_i = i
        if best_i is not None:
            tgt = nodes[best_i]
            ts = tgt["text"].lstrip()
            # If the target span starts with one symbol followed by operators (e.g. `1) =`), split cleanly
            if len(ts) >= 2 and ts[0].isalnum() and not ts[1].isalnum():
                lead_len = (len(tgt["text"]) - len(ts)) + 1
                frac_w = lead_len / max(1, len(tgt["text"]))
                split_x = tgt["x0"] + (tgt["x1"] - tgt["x0"]) * frac_w
                head_node = dict(tgt)
                head_node["text"] = tgt["text"][:lead_len]
                head_node["x1"] = split_x
                head_node["accent"] = acc_cmd
                tgt["text"] = tgt["text"][lead_len:]
                tgt["x0"] = split_x
                nodes.insert(best_i, head_node)
            else:
                tgt["accent"] = acc_cmd

    return nodes


def _combine_multi_piece_cmex(
    nodes: list[dict[str, Any]],
    body_font_size: float,
) -> list[dict[str, Any]]:
    """Collapse stacked PUA tall-bracket pieces (`\\uf8ee..`, `\\uf8f9..`) into single delimiter nodes."""
    used: set[int] = set()
    out: list[dict[str, Any]] = []
    for i, n in enumerate(nodes):
        if i in used:
            continue
        if n["kind"] == "raw" and n["is_cmex"]:
            ch = n["text"].strip()
            group_set = (
                _CMEX_MULTI_LEFT
                if ch in _CMEX_MULTI_LEFT
                else (_CMEX_MULTI_RIGHT if ch in _CMEX_MULTI_RIGHT else None)
            )
            if group_set is not None:
                members = [i]
                for j, m in enumerate(nodes):
                    if j == i or j in used:
                        continue
                    if (
                        m["kind"] == "raw"
                        and m["is_cmex"]
                        and m["text"].strip() in group_set
                        and abs(m["x0"] - n["x0"]) <= 4.5
                    ):
                        members.append(j)
                members_sorted = sorted(members, key=lambda idx: nodes[idx]["y0"])
                # Split into vertical runs if two stacked brackets exist at same x column
                y_prev = nodes[members_sorted[0]]["y1"]
                run = [members_sorted[0]]
                for idx in members_sorted[1:]:
                    if nodes[idx]["y0"] - y_prev <= body_font_size * 1.4:
                        run.append(idx)
                        y_prev = max(y_prev, nodes[idx]["y1"])
                    else:
                        break
                for idx in run:
                    used.add(idx)
                rep = "[" if group_set is _CMEX_MULTI_LEFT else "]"
                y0 = min(nodes[k]["y0"] for k in run)
                y1 = max(nodes[k]["y1"] for k in run)
                x0 = min(nodes[k]["x0"] for k in run)
                x1 = max(nodes[k]["x1"] for k in run)
                out.append(
                    {
                        "kind": "cmex_delim",
                        "delim": rep,
                        "is_open": (rep == "["),
                        "is_cases": False,
                        "x0": x0,
                        "y0": y0,
                        "x1": x1,
                        "y1": y1,
                        "cy": (y0 + y1) / 2.0,
                        "oy": (y0 + y1) / 2.0,
                        "size": y1 - y0,
                    }
                )
                continue
        if n["kind"] == "raw" and n["is_cmex"]:
            ch = n["text"].strip()
            if ch in _CMEX_OPEN_SQ:
                out.append({**n, "kind": "cmex_delim", "delim": "[", "is_open": True, "is_cases": False})
                used.add(i)
                continue
            if ch in _CMEX_CLOSE_SQ:
                out.append({**n, "kind": "cmex_delim", "delim": "]", "is_open": False, "is_cases": False})
                used.add(i)
                continue
            if ch in _CMEX_OPEN_PAREN:
                out.append({**n, "kind": "cmex_delim", "delim": "(", "is_open": True, "is_cases": False})
                used.add(i)
                continue
            if ch in _CMEX_CLOSE_PAREN:
                out.append({**n, "kind": "cmex_delim", "delim": ")", "is_open": False, "is_cases": False})
                used.add(i)
                continue
            if ch in _CMEX_CASES_BRACE:
                out.append({**n, "kind": "cmex_delim", "delim": "{", "is_open": True, "is_cases": True})
                used.add(i)
                continue
        out.append(n)
    return out


def _encode_node_atom(node: dict[str, Any]) -> tuple[str, str]:
    """Return `(typst_expr, fallback_text)` for a single raw or composite node."""
    if node["kind"] == "atom":
        return str(node["typst"]), str(node["fallback"])
    if node["kind"] != "raw":
        return "", ""
    st = str(node["text"]).strip()
    if not st:
        return "", ""
    m_dots = _DOTTED_ELLIPSIS_RE.match(st)
    if m_dots:
        comma = m_dots.group(1)
        if comma:
            return "dots.h ,", "..., "
        return "dots.h", "..."
    if st in ("...", "…"):
        return "dots.h", "..."
    if st in (". . .", ". ."):
        return "dots.h", "..."
    t_atom, f_atom = _encode_typst_math_atom(st, str(node.get("font", "")))
    if node.get("accent") and t_atom:
        t_atom = f"{node['accent']}({t_atom})"
    return t_atom, f_atom


def _cluster_nodes_by_rows(
    nodes: list[dict[str, Any]],
    body_font_size: float,
) -> list[list[dict[str, Any]]]:
    """Cluster 2D nodes into visual horizontal rows without splitting collapsed fractions."""
    if not nodes:
        return []
    anchors = [
        n for n in nodes
        if n["kind"] == "atom" or float(n.get("size", body_font_size)) >= body_font_size * 0.78
    ]
    if not anchors:
        anchors = list(nodes)

    anchors_sorted = sorted(anchors, key=lambda n: n["cy"])
    rows_anchors: list[list[dict[str, Any]]] = []
    for n in anchors_sorted:
        if not rows_anchors:
            rows_anchors.append([n])
            continue
        row = rows_anchors[-1]
        row_cy = sum(a["cy"] for a in row) / len(row)
        row_y0 = min(a["y0"] for a in row)
        row_y1 = max(a["y1"] for a in row)
        # Merge into same row when centers align closely OR vertical spans strongly overlap
        v_ov = min(row_y1, n["y1"]) - max(row_y0, n["y0"])
        is_tall = (n["kind"] == "atom" and (n["y1"] - n["y0"]) >= body_font_size * 1.8) or (
            (row_y1 - row_y0) >= body_font_size * 1.8
        )
        if (
            abs(n["cy"] - row_cy) <= body_font_size * 0.68
            or (is_tall and v_ov >= -1.0 and abs(n["cy"] - row_cy) <= max(n["y1"] - n["y0"], row_y1 - row_y0) * 0.55)
            or (v_ov >= 2.0 and abs(n["cy"] - row_cy) <= body_font_size * 1.15)
        ):
            row.append(n)
        else:
            rows_anchors.append([n])

    row_cys = [sum(a["cy"] for a in r) / len(r) for r in rows_anchors]
    rows: list[list[dict[str, Any]]] = [[] for _ in rows_anchors]
    for n in nodes:
        if n["kind"] == "atom":
            ref_y = n["cy"]
        else:
            ref_y = n["oy"]
        best_r = min(range(len(row_cys)), key=lambda ri: abs(row_cys[ri] - ref_y))
        rows[best_r].append(n)

    for r in rows:
        r.sort(key=lambda n: n["x0"])
    return [r for r in rows if r]


def _compile_1d_nodes(
    nodes: list[dict[str, Any]],
    base_y: float | None,
    body_font_size: float,
    c5a_ctx: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Compile a single horizontal row of raw/composite nodes into `(typst_expr, fallback)`."""
    if not nodes:
        return "", ""
    ordered = sorted(nodes, key=lambda n: (n["x0"], n["y0"]))

    local_raw_max = max(
        (float(n.get("size", body_font_size) or body_font_size) for n in ordered if n["kind"] == "raw"),
        default=body_font_size,
    )
    ref_sz = min(body_font_size, local_raw_max)

    if c5a_ctx is not None:
        c5a_res = evaluate_production_1d_nodes_c5a(
            ordered,
            body_font_size=ref_sz,
            page=c5a_ctx.get("page"),
            line_context_spans=c5a_ctx.get("line_context_spans") or (),
            block_id=str(c5a_ctx.get("block_id") or "blk_0"),
            structural_context_kind=str(c5a_ctx.get("structural_context_kind") or "DISPLAY_EQUATION"),
        )
        if c5a_res.intercepted:
            raise _C5aGuardIntercepted(c5a_res)

    if base_y is None:
        main_oys = [
            float(n["oy"])
            for n in ordered
            if n["kind"] == "atom" or float(n.get("size", ref_sz)) >= ref_sz * 0.86
        ]
        if main_oys:
            main_oys.sort()
            base_y = main_oys[len(main_oys) // 2]
        else:
            base_y = sorted(float(n["oy"]) for n in ordered)[len(ordered) // 2]

    _NO_SCRIPT_TAIL = (
        "(", "[", "{", "=", "+", "-", ",", "<=", ">=", "!=", "->", "=>", "<=>",
        "dot.op", "times", "times.o", "slash.o", "plus.o", "bar.v", "slash",
    )
    entries: list[dict[str, Any]] = []
    for n in ordered:
        t_atom, f_atom = _encode_node_atom(n)
        if not t_atom:
            continue
        sz = float(n.get("size", ref_sz) or ref_sz)
        oy = float(n.get("oy", base_y))
        dy = oy - base_y
        is_script_sz = (n["kind"] == "raw") and (sz <= ref_sz * 0.88)
        can_attach = (
            bool(entries)
            and entries[-1]["can_script"]
            and not entries[-1]["raw_base_t"].endswith(_NO_SCRIPT_TAIL)
            and (n["x0"] - entries[-1]["x1"]) <= body_font_size * 1.4
        )
        if is_script_sz and dy >= 0.85 and can_attach:
            entries[-1]["sub_t"].append(t_atom.strip())
            entries[-1]["sub_f"].append(f_atom)
            entries[-1]["x1"] = max(entries[-1]["x1"], n["x1"])
        elif is_script_sz and dy <= -0.85 and can_attach:
            sup_clean = t_atom.strip()
            if sup_clean == "'" and not entries[-1]["sup_t"] and not entries[-1]["sub_t"]:
                entries[-1]["prime"] = entries[-1]["prime"] + "'"
            else:
                entries[-1]["sup_t"].append(sup_clean)
                entries[-1]["sup_f"].append(f_atom)
            entries[-1]["x1"] = max(entries[-1]["x1"], n["x1"])
        else:
            entries.append(
                {
                    "raw_base_t": t_atom.strip(),
                    "base_t": t_atom,
                    "base_f": f_atom,
                    "sub_t": [],
                    "sub_f": [],
                    "sup_t": [],
                    "sup_f": [],
                    "prime": "",
                    "can_script": n.get("kind") in ("raw", "atom"),
                    "x1": float(n["x1"]),
                }
            )

    t_toks: list[str] = []
    f_toks: list[str] = []
    for ent in entries:
        bt = f"{ent['base_t']}{ent['prime']}"
        bf = f"{ent['base_f']}{ent['prime']}"
        if ent["sub_t"]:
            sub_t = " ".join(ent["sub_t"]).strip()
            sub_f = "".join(ent["sub_f"]).strip()
            bt = f"{bt}_({sub_t})"
            bf = f"{bf}_{sub_f}"
        if ent["sup_t"]:
            sup_t = " ".join(ent["sup_t"]).strip()
            sup_f = "".join(ent["sup_f"]).strip()
            bt = f"{bt}^({sup_t})"
            bf = f"{bf}^{sup_f}"
        t_toks.append(bt)
        f_toks.append(bf)

    typst_s = re.sub(r"\s+", " ", " ".join(t_toks)).strip()
    fb_s = re.sub(r"\s+", " ", " ".join(f_toks)).strip()
    return typst_s, fb_s


def _fold_fraction_bars(
    nodes: list[dict[str, Any]],
    bars: list[tuple[float, float, float]],
    body_font_size: float,
    c5a_ctx: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Fold numerator/denominator clusters around vector fraction bars into `frac(num, den)` atoms."""
    if not nodes or not bars:
        return nodes
    cur = list(nodes)
    # Only consider bars near this node cloud
    min_x = min(n["x0"] for n in cur) - 6.0
    max_x = max(n["x1"] for n in cur) + 6.0
    min_y = min(n["y0"] for n in cur) - 4.0
    max_y = max(n["y1"] for n in cur) + 4.0
    local_bars = [
        b for b in bars if b[2] >= min_x and b[0] <= max_x and min_y <= b[1] <= max_y
    ]

    for b_idx, (bx0, by, bx1) in enumerate(local_bars):
        bw = bx1 - bx0

        upper_wall = max(
            (ob[1] for oi, ob in enumerate(local_bars) if oi != b_idx and ob[1] < by - 2.0 and ob[2] >= bx0 - 2.0 and ob[0] <= bx1 + 2.0),
            default=float("-inf"),
        )
        lower_wall = min(
            (ob[1] for oi, ob in enumerate(local_bars) if oi != b_idx and ob[1] > by + 2.0 and ob[2] >= bx0 - 2.0 and ob[0] <= bx1 + 2.0),
            default=float("inf"),
        )

        def _x_belongs(n: dict[str, Any]) -> bool:
            if n.get("kind") == "cmex_delim":
                return False
            ncx = (n["x0"] + n["x1"]) / 2.0
            nw = n["x1"] - n["x0"]
            if (bx0 - 2.5) <= ncx <= (bx1 + 2.5):
                return nw <= max(bw + 8.0, bw * 1.6)
            return False

        cand_above = [
            i for i, n in enumerate(cur)
            if _x_belongs(n)
            and n["cy"] < by
            and n["y1"] <= by + 2.5
            and (by - n["y1"]) <= body_font_size * 1.15
            and n["cy"] > upper_wall + 1.0
            and (upper_wall == float("-inf") or (by - upper_wall) > 32.0 or (by - n["cy"]) <= (n["cy"] - upper_wall))
        ]
        cand_below = [
            i for i, n in enumerate(cur)
            if _x_belongs(n)
            and n["cy"] > by
            and n["y0"] >= by - 2.5
            and (n["y0"] - by) <= body_font_size * 1.15
            and n["cy"] < lower_wall - 1.0
            and (lower_wall == float("inf") or (lower_wall - by) > 32.0 or (n["cy"] - by) <= (lower_wall - n["cy"]))
        ]
        if not cand_above or not cand_below:
            continue

        # Grow outward tightly from `by` so unrelated rows above/below aren't swept into the fraction
        def _tight_group(indices: list[int], above: bool) -> list[int]:
            if above:
                ordered = sorted(indices, key=lambda idx: -cur[idx]["y1"])
                anchors = [idx for idx in ordered if by - cur[idx]["y1"] <= body_font_size * 0.50]
                if not anchors:
                    return []
                anchor_y0 = min(cur[idx]["y0"] for idx in anchors)
                anchor_max_sz = max(float(cur[idx].get("size", body_font_size)) for idx in anchors)
                band_top = anchor_y0
                kept: list[int] = []
                for idx in ordered:
                    n = cur[idx]
                    n_sz = float(n.get("size", body_font_size))
                    if idx not in anchors and anchor_max_sz <= body_font_size * 0.88 and n_sz >= body_font_size * 0.96 and n["y0"] < anchor_y0 - 0.5:
                        continue
                    if n["y1"] >= band_top - 0.5:
                        kept.append(idx)
                        band_top = min(band_top, n["y0"])
                return kept
            ordered = sorted(indices, key=lambda idx: cur[idx]["y0"])
            anchors = [idx for idx in ordered if cur[idx]["y0"] - by <= body_font_size * 0.50]
            if not anchors:
                return []
            anchor_y1 = max(cur[idx]["y1"] for idx in anchors)
            anchor_max_sz = max(float(cur[idx].get("size", body_font_size)) for idx in anchors)
            band_bot = anchor_y1
            kept = []
            for idx in ordered:
                n = cur[idx]
                n_sz = float(n.get("size", body_font_size))
                if idx not in anchors and anchor_max_sz <= body_font_size * 0.88 and n_sz >= body_font_size * 0.96 and n["y1"] > anchor_y1 + 0.5:
                    continue
                if n["y0"] <= band_bot + 0.5:
                    kept.append(idx)
                    band_bot = max(band_bot, n["y1"])
            return kept

        num_idx = _tight_group(cand_above, above=True)
        den_idx = _tight_group(cand_below, above=False)
        if not num_idx or not den_idx:
            continue

        num_nodes = [cur[i] for i in num_idx]
        den_nodes = [cur[i] for i in den_idx]
        num_bars = [
            ob for oi, ob in enumerate(local_bars)
            if oi < b_idx and ob[0] >= bx0 - 3.0 and ob[2] <= bx1 + 3.0 and ob[1] < by - 2.0 and ob[1] > upper_wall
        ]
        den_bars = [
            ob for oi, ob in enumerate(local_bars)
            if oi < b_idx and ob[0] >= bx0 - 3.0 and ob[2] <= bx1 + 3.0 and ob[1] > by + 2.0 and ob[1] < lower_wall
        ]
        frac_ctx = _with_c5a_ctx_kind(c5a_ctx, "NESTED_FRACTION")
        num_t, num_f = _reconstruct_nodes_to_typst(num_nodes, num_bars, body_font_size, is_display=False, c5a_ctx=frac_ctx)
        den_t, den_f = _reconstruct_nodes_to_typst(den_nodes, den_bars, body_font_size, is_display=False, c5a_ctx=frac_ctx)
        if not num_t or not den_t:
            continue

        drop = set(num_idx) | set(den_idx)
        nx0 = min([bx0] + [cur[i]["x0"] for i in drop])
        nx1 = max([bx1] + [cur[i]["x1"] for i in drop])
        ny0 = min(cur[i]["y0"] for i in drop)
        ny1 = max(cur[i]["y1"] for i in drop)
        cur = [n for i, n in enumerate(cur) if i not in drop]
        cur.append(
            {
                "kind": "atom",
                "typst": f"frac({num_t}, {den_t})",
                "fallback": f"{num_f}/{den_f}",
                "x0": nx0,
                "y0": ny0,
                "x1": nx1,
                "y1": ny1,
                "cy": by,
                "oy": by + body_font_size * 0.28,
                "size": max(body_font_size, ny1 - ny0),
            }
        )
    return cur


def _split_matrix_row_cells(
    row_nodes: list[dict[str, Any]],
    col_intervals: list[tuple[float, float]] | None,
) -> list[list[dict[str, Any]]]:
    """Partition a matrix row into column buckets using global column intervals or internal whitespace gaps."""
    if not row_nodes:
        return []
    ordered = sorted(row_nodes, key=lambda n: n["x0"])
    if col_intervals and len(col_intervals) >= 2:
        cells: list[list[dict[str, Any]]] = [[] for _ in col_intervals]
        for n in ordered:
            ncx = (n["x0"] + n["x1"]) / 2.0
            best_c = min(
                range(len(col_intervals)),
                key=lambda ci: (
                    0.0
                    if col_intervals[ci][0] - 2.0 <= ncx <= col_intervals[ci][1] + 2.0
                    else min(abs(ncx - col_intervals[ci][0]), abs(ncx - col_intervals[ci][1])) + 10.0
                ),
            )
            cells[best_c].append(n)
        return cells

    # Fallback: single column unless large internal gaps cleanly split cells
    return [ordered]


def _fold_delimiters_and_cases(
    nodes: list[dict[str, Any]],
    bars: list[tuple[float, float, float]],
    body_font_size: float,
    c5a_ctx: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Collapse tall CMEX bracketed matrices/vectors (`mat(...)`, `lr(...)`) and piecewise braces (`cases(...)`)."""
    cur = list(nodes)

    # 1. Matched open/close CMEX brackets (innermost width first)
    for _ in range(32):
        delims = [(i, n) for i, n in enumerate(cur) if n.get("kind") == "cmex_delim" and not n.get("is_cases")]
        if len(delims) < 2:
            break
        best_pair: tuple[int, int, float] | None = None
        for a_i, open_n in delims:
            if not open_n.get("is_open"):
                continue
            want_close = "]" if open_n["delim"] == "[" else ")"
            for b_i, close_n in delims:
                if b_i == a_i or close_n.get("is_open") or close_n["delim"] != want_close:
                    continue
                if close_n["x0"] <= open_n["x0"]:
                    continue
                v_ov = min(open_n["y1"], close_n["y1"]) - max(open_n["y0"], close_n["y0"])
                if v_ov < -8.0 and abs(open_n["cy"] - close_n["cy"]) > 16.0:
                    continue
                width = close_n["x0"] - open_n["x1"]
                if best_pair is None or width < best_pair[2]:
                    best_pair = (a_i, b_i, width)
        if best_pair is None:
            break

        o_idx, c_idx, _ = best_pair
        open_n = cur[o_idx]
        close_n = cur[c_idx]
        top_y = min(open_n["y0"], close_n["y0"]) - 9.0
        min_span_h = body_font_size * 2.6 if open_n.get("size", body_font_size) <= body_font_size * 1.35 else (open_n["y1"] - open_n["y0"])
        cand_bot_limit = max(open_n["y1"], close_n["y1"], min(open_n["y0"], close_n["y0"]) + min_span_h) + 12.0
        interior_cand = [
            i
            for i, n in enumerate(cur)
            if i not in (o_idx, c_idx)
            and (open_n["x1"] - 2.0) <= ((n["x0"] + n["x1"]) / 2.0) <= (close_n["x0"] + 2.0)
            and top_y <= n["cy"] <= cand_bot_limit
        ]
        interior_cand.sort(key=lambda idx: cur[idx]["y0"])
        interior_idx: list[int] = []
        if interior_cand:
            band_y1 = max(open_n["y1"], close_n["y1"])
            for idx in interior_cand:
                n = cur[idx]
                if not interior_idx or n["y0"] - band_y1 <= body_font_size * 1.15:
                    interior_idx.append(idx)
                    band_y1 = max(band_y1, n["y1"])
                else:
                    break
        interior_nodes = [cur[i] for i in interior_idx]
        rows = _cluster_nodes_by_rows(interior_nodes, body_font_size)
        delim_ch = open_n["delim"]

        if not rows:
            typ_s, fb_s = f'lr({delim_ch} {delim_ch})', f"{delim_ch}{delim_ch}"
        elif len(rows) == 1:
            row_t, row_f = _reconstruct_nodes_to_typst(
                rows[0], bars, body_font_size, is_display=False, c5a_ctx=_with_c5a_ctx_kind(c5a_ctx, "BRACKETED_GROUP")
            )
            close_ch = "]" if delim_ch == "[" else ")"
            typ_s = f"lr({delim_ch} {row_t} {close_ch})"
            fb_s = f"{delim_ch}{row_f}{close_ch}"
        else:
            # Multi-row matrix or column vector: compute shared horizontal column bands across all rows
            all_x_segs: list[tuple[float, float]] = []
            for r in rows:
                for n in r:
                    all_x_segs.append((n["x0"] + 0.5, max(n["x0"] + 1.0, n["x1"] - 0.5)))
            all_x_segs.sort()
            merged_cols: list[tuple[float, float]] = []
            for sx0, sx1 in all_x_segs:
                if not merged_cols or sx0 - merged_cols[-1][1] > 4.5:
                    merged_cols.append((sx0, sx1))
                else:
                    merged_cols[-1] = (merged_cols[-1][0], max(merged_cols[-1][1], sx1))

            # If a single row only has commas separating columns or merged_cols == 1, treat as 1-col or detected cols
            col_spec = merged_cols if len(merged_cols) >= 2 else None
            num_cols = len(col_spec) if col_spec else 1
            compiled_rows: list[str] = []
            fb_rows: list[str] = []
            cell_ctx = _with_c5a_ctx_kind(c5a_ctx, "MATRIX_CELL")
            for r in rows:
                row_cells = _split_matrix_row_cells(r, col_spec)
                if len(row_cells) < num_cols:
                    row_cells.extend([[] for _ in range(num_cols - len(row_cells))])
                c_typ: list[str] = []
                c_fb: list[str] = []
                for c_nodes in row_cells[:num_cols]:
                    if not c_nodes:
                        c_typ.append("")
                        c_fb.append("")
                    else:
                        ct, cf = _reconstruct_nodes_to_typst(c_nodes, bars, body_font_size, is_display=False, c5a_ctx=cell_ctx)
                        # Clean trailing comma between matrix columns if PdfTeX left one
                        if ct.endswith(",") and num_cols >= 2:
                            ct = ct[:-1].strip()
                        c_typ.append(ct)
                        c_fb.append(cf)
                compiled_rows.append(", ".join(c_typ))
                fb_rows.append("  ".join(c_fb))
            close_ch = "]" if delim_ch == "[" else ")"
            typ_s = f'mat(delim: "{delim_ch}", ' + "; ".join(compiled_rows) + ")"
            fb_s = f"{delim_ch}" + " ; ".join(fb_rows) + f"{close_ch}"

        drop = set(interior_idx) | {o_idx, c_idx}
        nx0 = min(cur[i]["x0"] for i in drop)
        nx1 = max(cur[i]["x1"] for i in drop)
        ny0 = min(cur[i]["y0"] for i in drop)
        ny1 = max(cur[i]["y1"] for i in drop)
        cur = [n for i, n in enumerate(cur) if i not in drop]
        cur.append(
            {
                "kind": "atom",
                "typst": typ_s,
                "fallback": fb_s,
                "x0": nx0,
                "y0": ny0,
                "x1": nx1,
                "y1": ny1,
                "cy": (ny0 + ny1) / 2.0,
                "oy": ((ny0 + ny1) / 2.0) + body_font_size * 0.25,
                "size": max(body_font_size, ny1 - ny0),
            }
        )

    # 2. Piecewise curly cases braces (`CMEX` `'('`)
    for _ in range(8):
        brace_idx = next(
            (i for i, n in enumerate(cur) if n.get("kind") == "cmex_delim" and n.get("is_cases")),
            None,
        )
        if brace_idx is None:
            break
        br = cur[brace_idx]
        brace_bot = max(br["y1"], br["y0"] + body_font_size * 2.8) + 8.0
        interior_idx = [
            i
            for i, n in enumerate(cur)
            if i != brace_idx
            and n["x0"] >= br["x1"] - 2.0
            and (br["y0"] - 6.0) <= n["cy"] <= brace_bot
        ]
        if not interior_idx:
            cur[brace_idx] = {"kind": "raw", "x0": br["x0"], "y0": br["y0"], "x1": br["x1"], "y1": br["y1"], "cy": br["cy"], "oy": br["oy"], "size": br["size"], "font": "CMR10", "text": "{", "accent": None, "is_cmex": False}
            continue
        rows = _cluster_nodes_by_rows([cur[i] for i in interior_idx], body_font_size)
        case_rows_t: list[str] = []
        case_rows_f: list[str] = []
        for r in rows:
            r_sorted = sorted(r, key=lambda n: n["x0"])
            best_gap_i: int | None = None
            best_gap = 6.0
            for gi in range(len(r_sorted) - 1):
                gap = r_sorted[gi + 1]["x0"] - r_sorted[gi]["x1"]
                if gap > best_gap:
                    best_gap = gap
                    best_gap_i = gi
            cases_ctx = _with_c5a_ctx_kind(c5a_ctx, "CASES_BRANCH")
            if best_gap_i is not None:
                left_t, left_f = _compile_1d_nodes(r_sorted[: best_gap_i + 1], None, body_font_size, c5a_ctx=cases_ctx)
                right_t, right_f = _compile_1d_nodes(r_sorted[best_gap_i + 1 :], None, body_font_size, c5a_ctx=cases_ctx)
                case_rows_t.append(f"{left_t} & quad {right_t}")
                case_rows_f.append(f"{left_f} ({right_f})")
            else:
                rt, rf = _compile_1d_nodes(r_sorted, None, body_font_size, c5a_ctx=cases_ctx)
                case_rows_t.append(rt)
                case_rows_f.append(rf)
        drop = set(interior_idx) | {brace_idx}
        nx0 = min(cur[i]["x0"] for i in drop)
        nx1 = max(cur[i]["x1"] for i in drop)
        ny0 = min(cur[i]["y0"] for i in drop)
        ny1 = max(cur[i]["y1"] for i in drop)
        cur = [n for i, n in enumerate(cur) if i not in drop]
        cur.append(
            {
                "kind": "atom",
                "typst": f"cases({', '.join(case_rows_t)})",
                "fallback": "{ " + "; ".join(case_rows_f) + " }",
                "x0": nx0,
                "y0": ny0,
                "x1": nx1,
                "y1": ny1,
                "cy": (ny0 + ny1) / 2.0,
                "oy": ((ny0 + ny1) / 2.0) + body_font_size * 0.25,
                "size": max(body_font_size, ny1 - ny0),
            }
        )
    return cur


def _fold_big_ops(
    nodes: list[dict[str, Any]],
    body_font_size: float,
    c5a_ctx: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Attach stacked or side limits (`_lower`, `^upper`) to CMEX big operators (`sum`, `product`, `integral`)."""
    cur = list(nodes)
    for _ in range(16):
        op_idx = next(
            (
                i
                for i, n in enumerate(cur)
                if n["kind"] == "raw" and n.get("is_cmex") and n["text"].strip() in _CMEX_BIG_OP
            ),
            None,
        )
        if op_idx is None:
            break
        op = cur[op_idx]
        op_t, op_f = _CMEX_BIG_OP[op["text"].strip()]
        op_cy = op["cy"]
        next_main_x0 = min(
            (
                m["x0"]
                for j, m in enumerate(cur)
                if j != op_idx
                and not m.get("is_cmex")
                and float(m.get("size", body_font_size) or body_font_size) >= body_font_size * 0.88
                and m["x0"] > op["x1"] - 1.0
                and abs(m["cy"] - op_cy) <= body_font_size
            ),
            default=op["x1"] + 16.0,
        )

        lower_idx: list[int] = []
        upper_idx: list[int] = []
        for i, n in enumerate(cur):
            if i == op_idx or n["kind"] != "raw" or n.get("is_cmex"):
                continue
            sz = float(n.get("size", body_font_size) or body_font_size)
            if sz > body_font_size * 0.88:
                continue
            ncx = (n["x0"] + n["x1"]) / 2.0
            # Limit either centered above/below op OR strictly before next full-size operand
            side_hi = min(op["x1"] + 16.0, next_main_x0 - 0.5)
            is_stacked_x = (op["x0"] - 6.0) <= ncx <= (op["x1"] + 6.0) and ncx < next_main_x0 - 0.5
            is_side_x = (
                (op["x1"] - 2.0) <= n["x0"] < side_hi
                and ncx < side_hi
                and n["y0"] <= op["y1"] + 2.0
                and n["y1"] >= op["y0"] - 2.0
            )
            if not (is_stacked_x or is_side_x):
                continue
            if n["cy"] < op_cy and (op["y0"] - n["y1"]) <= 6.5 and n["y1"] <= op_cy + 2.0:
                if abs(n["y0"] - op["y0"]) <= 10.0 or n["y1"] <= op["y0"] + 2.0:
                    upper_idx.append(i)
            elif n["cy"] > op_cy and (n["y0"] - op["y1"]) <= 6.5 and n["y0"] >= op_cy - 2.0:
                if abs(n["y1"] - op["y1"]) <= 10.0 or n["y0"] >= op["y1"] - 2.0:
                    lower_idx.append(i)

        lim_ctx = _with_c5a_ctx_kind(c5a_ctx, "BIG_OP_LIMIT")
        lower_t, lower_f = (
            _compile_1d_nodes([cur[i] for i in lower_idx], None, body_font_size, c5a_ctx=lim_ctx) if lower_idx else ("", "")
        )
        upper_t, upper_f = (
            _compile_1d_nodes([cur[i] for i in upper_idx], None, body_font_size, c5a_ctx=lim_ctx) if upper_idx else ("", "")
        )
        typ_s = op_t
        fb_s = op_f
        if lower_t:
            typ_s += f"_({lower_t})"
            fb_s += f"_{{{lower_f}}}"
        if upper_t:
            typ_s += f"^({upper_t})"
            fb_s += f"^{{{upper_f}}}"

        drop = {op_idx} | set(lower_idx) | set(upper_idx)
        nx0 = min(cur[i]["x0"] for i in drop)
        nx1 = max(cur[i]["x1"] for i in drop)
        ny0 = min(cur[i]["y0"] for i in drop)
        ny1 = max(cur[i]["y1"] for i in drop)
        cur = [n for i, n in enumerate(cur) if i not in drop]
        cur.append(
            {
                "kind": "atom",
                "typst": typ_s,
                "fallback": fb_s,
                "x0": nx0,
                "y0": ny0,
                "x1": nx1,
                "y1": ny1,
                "cy": op_cy,
                "oy": op_cy + body_font_size * 0.25,
                "size": max(body_font_size, ny1 - ny0),
            }
        )
    return cur


def _reconstruct_nodes_to_typst(
    nodes: list[dict[str, Any]],
    bars: list[tuple[float, float, float]],
    body_font_size: float,
    *,
    is_display: bool = True,
    c5a_ctx: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Recursively reconstruct normalized math nodes into `(typst_expr, fallback_text)`."""
    if not nodes:
        return "", ""
    cur = _fold_fraction_bars(nodes, bars, body_font_size, c5a_ctx=c5a_ctx)
    cur = _fold_delimiters_and_cases(cur, bars, body_font_size, c5a_ctx=c5a_ctx)
    cur = _fold_big_ops(cur, body_font_size, c5a_ctx=c5a_ctx)

    if is_display and len(cur) >= 2:
        rows = _cluster_nodes_by_rows(cur, body_font_size)
        if len(rows) >= 2:
            line_ts: list[str] = []
            line_fs: list[str] = []
            for r in rows:
                lt, lf = _compile_1d_nodes(r, None, body_font_size, c5a_ctx=c5a_ctx)
                if lt:
                    line_ts.append(lt)
                    line_fs.append(lf)
            return " \\ ".join(line_ts), "\n".join(line_fs)

    return _compile_1d_nodes(cur, None, body_font_size, c5a_ctx=c5a_ctx)


def check_spans_c5a_with_2d_decomposition(
    spans: list[dict[str, Any]],
    *,
    hbars: list[dict[str, Any]] | None = None,
    body_font_size: float = 10.5,
    page: fitz.Page | None = None,
    line_context_spans: list[dict[str, Any]] | None = None,
    block_id: str = "blk_0",
    structural_context_kind: str = "STANDALONE_INLINE",
) -> ProductionC5aGuardResult:
    """Run C5a leaf evaluation after `_split_and_prepare_raw_nodes` + 2D fraction/matrix/big-op folding."""
    if not spans or not any(ch in C5A_SIGN_CHARS for sp in spans for ch in str(sp.get("text", ""))):
        return ProductionC5aGuardResult(intercepted=False)
    nodes = _split_and_prepare_raw_nodes(spans, body_font_size)
    nodes = _combine_multi_piece_cmex(nodes, body_font_size)
    norm_bars = _normalize_hbars_list(hbars)
    c5a_ctx = {
        "page": page,
        "line_context_spans": line_context_spans or (),
        "block_id": block_id,
        "structural_context_kind": structural_context_kind,
    }
    try:
        _reconstruct_nodes_to_typst(
            nodes, norm_bars, body_font_size, is_display=False, c5a_ctx=c5a_ctx
        )
    except _C5aGuardIntercepted as exc:
        return exc.result
    return ProductionC5aGuardResult(intercepted=False)


def reconstruct_spans_to_typst_math(
    spans: list[dict[str, Any]],
    *,
    hbars: list[dict[str, Any]] | None = None,
    base_y: float | None = None,
    body_font_size: float = 10.5,
    is_display: bool = True,
    page: fitz.Page | None = None,
    region_bbox: list[float] | None = None,
    line_context_spans: list[dict[str, Any]] | None = None,
    block_id: str = "blk_0",
    guard_diagnostics_out: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Reconstruct PyMuPDF span dicts + horizontal fraction bars into native Typst math."""
    del base_y, region_bbox
    nodes = _split_and_prepare_raw_nodes(spans, body_font_size)
    nodes = _combine_multi_piece_cmex(nodes, body_font_size)
    norm_bars = _normalize_hbars_list(hbars)
    c5a_ctx = {
        "page": page,
        "line_context_spans": line_context_spans or (),
        "block_id": block_id,
        "structural_context_kind": "DISPLAY_EQUATION" if is_display else "TABLE_CELL",
    }
    try:
        typst_s, fb_s = _reconstruct_nodes_to_typst(
            nodes, norm_bars, body_font_size, is_display=is_display, c5a_ctx=c5a_ctx
        )
    except _C5aGuardIntercepted as exc:
        if guard_diagnostics_out is not None:
            guard_diagnostics_out.update(exc.result.to_metadata())
        _, fb_raw = _compile_1d_nodes(nodes, None, body_font_size, c5a_ctx=None)
        raw_fb = fb_raw or " ".join(str(sp.get("text", "")).strip() for sp in spans if str(sp.get("text", "")).strip())
        return "", raw_fb.strip()
    if not is_display and typst_s:
        typst_s = typst_s.replace(" \\ ", " ")
    if "\u20d7" in typst_s:
        typst_s = re.sub(
            r"\u20d7\s*(bold\([A-Za-z0-9]+\)|[A-Za-z0-9]+)",
            r"arrow(\1)",
            typst_s,
        ).replace("\u20d7", "")
    return wrap_burmese_in_typst_math(typst_s.strip()), fb_s.strip()


def reconstruct_block_to_typst_math(
    raw_block: dict[str, Any],
    *,
    page: fitz.Page | None = None,
    page_drawings: list[dict[str, Any]] | None = None,
    prefiltered_hbars: list[dict[str, Any]] | None = None,
    body_font_size: float = 10.5,
    block_id: str = "blk_0",
    guard_diagnostics_out: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Reconstruct a PyMuPDF text block dict (e.g., display equation) into native Typst math."""
    spans: list[dict[str, Any]] = []
    seen_sp: set[tuple[str, int, int, int, int]] = set()
    for ln in raw_block.get("lines", []):
        for sp in ln.get("spans", []):
            txt_s = str(sp.get("text", "")).strip()
            if txt_s:
                spans.append(sp)
                bb = sp.get("bbox")
                if bb and len(bb) == 4:
                    seen_sp.add((txt_s, round(float(bb[0])), round(float(bb[1])), round(float(bb[2])), round(float(bb[3]))))
    if not spans:
        return "", ""
    reg_bbox: list[float] | None = None
    s_boxes = [sp.get("bbox") for sp in spans if sp.get("bbox") and len(sp["bbox"]) == 4]
    if s_boxes:
        reg_bbox = [
            min(float(b[0]) for b in s_boxes),
            min(float(b[1]) for b in s_boxes),
            max(float(b[2]) for b in s_boxes),
            max(float(b[3]) for b in s_boxes),
        ]
    if page is not None and s_boxes:
        clip_r = fitz.Rect(
            reg_bbox[0] - 12.0,
            reg_bbox[1] - 4.0,
            reg_bbox[2] + 12.0,
            reg_bbox[3] + 4.0,
        )
        pdict = page.get_text("dict", clip=clip_r) or {}
        for blk in pdict.get("blocks", []):
            if blk.get("type") != 0:
                continue
            for ln in blk.get("lines", []):
                for sp in ln.get("spans", []):
                    if "CMEX" not in str(sp.get("font", "")).upper():
                        continue
                    txt_s = str(sp.get("text", "")).strip()
                    bb = sp.get("bbox")
                    if not txt_s or not bb or len(bb) != 4:
                        continue
                    sig = (txt_s, round(float(bb[0])), round(float(bb[1])), round(float(bb[2])), round(float(bb[3])))
                    if sig not in seen_sp:
                        seen_sp.add(sig)
                        spans.append(sp)
    if prefiltered_hbars is not None:
        hbars = prefiltered_hbars
    elif page_drawings is not None:
        hbars = filter_fraction_bar_drawings(page_drawings)
    elif page is not None:
        hbars = filter_fraction_bar_drawings(page.get_drawings())
    else:
        hbars = []
    return reconstruct_spans_to_typst_math(
        spans,
        hbars=hbars,
        body_font_size=body_font_size,
        is_display=True,
        page=page,
        region_bbox=reg_bbox,
        block_id=block_id,
        guard_diagnostics_out=guard_diagnostics_out,
    )


def reconstruct_region_to_typst_math(
    page: fitz.Page,
    rect: list[float],
    *,
    prefiltered_hbars: list[dict[str, Any]] | None = None,
    body_font_size: float = 10.5,
    block_id: str = "blk_0",
    guard_diagnostics_out: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Reconstruct math spans + fraction bars inside a PDF rectangle (e.g. a table cell) into Typst math."""
    if not rect or len(rect) != 4:
        return "", ""
    clip = fitz.Rect(float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3]))
    if clip.is_empty or clip.width < 1.0 or clip.height < 1.0:
        return "", ""
    pdict = page.get_text("dict", clip=clip) or {}
    spans: list[dict[str, Any]] = []
    for blk in pdict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            for sp in ln.get("spans", []):
                if str(sp.get("text", "")).strip():
                    spans.append(sp)
    if not spans:
        return "", ""
    hbars = prefiltered_hbars if prefiltered_hbars is not None else filter_fraction_bar_drawings(page.get_drawings())
    # Filter horizontal bars strictly intersecting the region (handles 0-height bars)
    local_hbars: list[dict[str, Any]] = []
    for d in hbars:
        r = d.get("rect")
        if r is None:
            continue
        if (
            float(r.x1) >= float(rect[0]) - 2.0
            and float(r.x0) <= float(rect[2]) + 2.0
            and float(r.y1) >= float(rect[1]) - 2.0
            and float(r.y0) <= float(rect[3]) + 2.0
        ):
            local_hbars.append(d)
    return reconstruct_spans_to_typst_math(
        spans,
        hbars=local_hbars,
        body_font_size=body_font_size,
        is_display=True,
        page=page,
        region_bbox=[float(v) for v in rect],
        block_id=block_id,
        guard_diagnostics_out=guard_diagnostics_out,
    )
