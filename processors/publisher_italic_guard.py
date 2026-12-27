"""Stage 16 C1 production publisher-italic variable+script inline guard.

Ports the accepted isolated PoC (`processors/math_extraction_poc/publisher_italic_seed.py`)
and dual-script/display-fraction safeguard fix (`5a91ee19...`) verbatim for PyMuPDF
span dicts with ZERO threshold changes and ZERO MathIR schema modifications:

- Gate U1 diagnostic constants (exact parity with PoC `publisher_italic_seed.py`).
- Font-name italic evidence ONLY (`has_font_name_italic_evidence`), NEVER PDF `font_flags`.
- Raw nearby span dual-script check + display fraction-bar guard (never drop subscripts).
- Strict Left/Right Operational Boundary Table + Guard C footnote/emphasis/caption/unit checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Sequence


# Exact Gate U1 constants (must stay identical to `publisher_italic_seed.py`).
SCRIPT_SIZE_RATIO_MIN: float = 0.35
SCRIPT_SIZE_RATIO_MAX: float = 0.88
SCRIPT_GAP_MIN_RATIO: float = -0.18
SCRIPT_GAP_MAX_RATIO: float = 0.55
SUP_RISE_MIN_RATIO: float = 0.16
SUP_RISE_MAX_RATIO: float = 0.85
SUB_DROP_MIN_RATIO: float = 0.12
SUB_DROP_MAX_RATIO: float = 0.65

SCRIPT_CONT_GAP_MIN_RATIO: float = -0.12
SCRIPT_CONT_GAP_MAX_RATIO: float = 0.35
SCRIPT_CONT_BASE_TOL_RATIO: float = 0.15
SCRIPT_CONT_SIZE_TOL_RATIO: float = 0.12

_NON_BRIDGEABLE_PUNCT = frozenset(
    {";", ":", "?", "!", '"', "'", "\u201c", "\u201d", "\u2018", "\u2019", "\u2022", "\u2013", "\u2014"}
)
_OPEN_DELIMS = {"(": ")", "[": "]", "{": "}"}
_CLOSE_DELIMS = {")": "(", "]": "[", "}": "{"}
_REL_CHARS = frozenset({"=", "\u2260", "\u2264", "\u2265", "<", ">", "\u2248", "\u2261", "\u2208", "\u2209", "\u2282", "\u2286"})
_OP_CHARS = frozenset({"+", "-", "\u2212", "*", "\u00b7", "\u2219", "/", "\u00d7", "\u2218"})
_SIGN_CHARS = frozenset({"+", "-", "\u2212"})
_SENTENCE_TRAIL_CLOSERS = frozenset({")", "]", "}", '"', "'", "\u201d", "\u2019"})

_CAPTION_LABEL_WORDS = frozenset(
    {
        "figure", "fig", "fig.", "table", "tab", "tab.", "box", "section", "sec", "sec.",
        "chapter", "part", "appendix", "panel", "scheme", "plate", "listing", "algorithm",
        "eq", "eq.", "note",
    }
)
_SINGLE_LETTER_UNIT_NAMES = frozenset(
    {"m", "s", "g", "K", "A", "V", "W", "J", "N", "C", "F", "H", "L", "T", "B"}
)
_SINGLE_LETTER_PROSE_WORDS = frozenset({"a", "A", "I"})
_COMMON_INLINE_MATH_ASCII = frozenset({"xy", "uv", "ij", "jk", "ik", "mn", "pq", "rs"})
_KNOWN_MATH_FUNC_WORDS = frozenset(
    {
        "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan",
        "sinh", "cosh", "tanh", "coth", "log", "ln", "exp", "lim", "sup", "inf",
        "max", "min", "arg", "argmax", "argmin", "det", "dim", "ker", "deg", "gcd",
        "lcm", "diag", "tr", "rank", "mod", "sgn", "sign", "softmax", "sigmoid",
        "relu", "var", "cov", "grad", "div", "curl", "partial", "nabla", "logistic",
        "dx", "dy", "dt", "dz", "du", "dv",
    }
)

# Dedicated math / extension / unsupported font classification matching `font_registry.py`
_DEDICATED_MATH_ALIASES = (
    "newcmmath", "cambriamath", "xchartermath", "stixtwomath", "stixgeneral",
    "stixmath", "stixintegrals", "stixsize", "texgyretermesmath",
    "texgyrepagellamath", "texgyrebonummath", "texgyrescholamath",
    "latinmodernmath", "lmmath", "asanamath", "cmex", "newtxmi", "txmia",
    "txsys", "pxsy", "pazomath", "msbm", "msam", "cmmi", "cmsy", "rpxmi",
    "eulervm", "euclidmath",
)
_UNSUPPORTED_SYMBOL_ALWAYS = (
    "pxex", "mtex", "advp", "advmacmth", "advels", "arbortext", "pi_chars",
)
_UNSUPPORTED_SYMBOL_CONDITIONAL = ("advtt", "advot")

# Font-name italic regexes (identical to `publisher_italic_seed.py`; NEVER uses PDF font_flags)
_ITALIC_SUBSTRING_RE = re.compile(r"(italic|oblique|slant|kursiv)")
_ITALIC_TOKEN_RE = re.compile(r"(?:^|[-_.,\s])(it|ital|ita|obl|sl|ti|bi|mi|i)(?:$|[-_.,\s0-9])")
_ITALIC_TEX_PS_RE = re.compile(
    r"(?:^|[-_.,\s])(cmti|sfti|ptmri|ptmbi|phvro|phvbo|pcrro|pplri|pplbi|pncri|pbkdi|putri|pagko|pzcmi|utmri|qtmri|lmti)"
)
_ITALIC_WEIGHT_SUFFIX_RE = re.compile(
    r"(?:bold|reg|regu|regular|book|med|medium|demi|semi|light|roman|pro|mt|bq|std)(?:it|ital|ita|obl|sl)(?:mt|ot|ps|std|pro|bq|\d+)?$"
)
_ITALIC_CAMEL_RE = re.compile(r"[a-z0-9](?:It|Ital|Italic|Obl|Oblique|Slant)(?:[A-Z0-9]|$)")


def normalize_font_name(font_name: str) -> str:
    """Strip PDF subset prefixes (`ABCDEF+`) and lowercase deterministically."""
    if not font_name:
        return ""
    return font_name.strip().split("+", 1)[-1].lower()


def is_dedicated_math_font(font_name: str) -> bool:
    base = normalize_font_name(font_name)
    if not base:
        return False
    for alias in _DEDICATED_MATH_ALIASES:
        if alias in base:
            if alias.startswith("stix") and "text" in base:
                return False
            return True
    if "math" in base and "text" not in base:
        return True
    return False


def is_unsupported_symbol_font(font_name: str, raw_text: str = "") -> bool:
    base = normalize_font_name(font_name)
    if not base:
        return False
    if any(a in base for a in _UNSUPPORTED_SYMBOL_ALWAYS):
        return True
    if any(a in base for a in _UNSUPPORTED_SYMBOL_CONDITIONAL):
        if raw_text == "_" or any(ord(ch) < 0x20 or ord(ch) >= 0x80 for ch in raw_text):
            return True
    return False


def has_font_name_italic_evidence(font_name: str) -> bool:
    """Return True iff normalized font_name carries explicit italic/oblique token evidence.

    Excludes dedicated math fonts and unsupported symbol fonts, and ignores PDF font_flags.
    """
    raw_stripped = (font_name or "").strip().split("+", 1)[-1]
    norm = normalize_font_name(font_name)
    if not norm:
        return False
    if is_dedicated_math_font(font_name) or is_unsupported_symbol_font(font_name):
        return False
    if _ITALIC_CAMEL_RE.search(raw_stripped):
        return True
    low = norm.lower()
    if _ITALIC_SUBSTRING_RE.search(low):
        return True
    if _ITALIC_TOKEN_RE.search(low):
        return True
    if _ITALIC_TEX_PS_RE.search(low):
        return True
    if _ITALIC_WEIGHT_SUFFIX_RE.search(low):
        return True
    return False


def _is_bold_italic_font(font_name: str) -> bool:
    low = normalize_font_name(font_name)
    return "bold" in low or "-bd" in low


@dataclass(frozen=True)
class C1SeededTerm:
    """Accepted Stage 16 C1 inline term anchored to `v_spans` indices."""

    base_idx: int
    end_idx: int  # exclusive index in `v_spans` covering script spans
    script_indices: tuple[int, ...]
    base_char: str
    script_text: str
    script_kind: str  # "sup" | "sub"
    typst_expr: str
    fallback_text: str
    base_lead_prefix: str
    tail_ws: str
    run_bbox: tuple[float, float, float, float]
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "guard": "stage16_c1_publisher_italic",
            "outcome": "accepted",
            "base_char": self.base_char,
            "script_text": self.script_text,
            "script_kind": self.script_kind,
            "typst": self.typst_expr,
            **self.evidence,
        }


@dataclass(frozen=True)
class C1LineAnalysis:
    """Per-line C1 publisher-italic seeding and Guard C suppression result."""

    seeded_runs: tuple[C1SeededTerm, ...] = ()
    suppressed_nonmath_script_indices: frozenset[int] = frozenset()


def _span_oy(sp: dict[str, Any]) -> float:
    orig = sp.get("origin")
    if orig and len(orig) >= 2:
        return float(orig[1])
    return float(sp["bbox"][3])


def _span_size(sp: dict[str, Any], default_fs: float) -> float:
    return float(sp.get("size", default_fs) or default_fs)


def _trimmed_span_bbox(sp: dict[str, Any], lead_chars: int = 0, trail_chars: int = 0) -> tuple[float, float, float, float]:
    bb = sp["bbox"]
    x0, y0, x1, y1 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
    txt = str(sp.get("text", ""))
    n = len(txt)
    if n <= 0 or (lead_chars <= 0 and trail_chars <= 0) or (lead_chars + trail_chars) >= n:
        return (x0, y0, x1, y1)
    nx0 = x0 + (x1 - x0) * (lead_chars / n)
    nx1 = x1 - (x1 - x0) * (trail_chars / n)
    return (nx0, y0, nx1, y1)


def _classify_script_geometry(
    sg_text: str,
    sg_bbox: tuple[float, float, float, float],
    sg_oy: float,
    sg_fs: float,
    sg_font: str,
    base_bbox: tuple[float, float, float, float],
    base_oy: float,
    base_fs: float,
    line_fs: float,
    *,
    has_lead_space: bool = False,
) -> tuple[str, dict[str, float]] | None:
    """Classify candidate script span as 'sup' or 'sub' using Gate U1 ratios."""
    if not sg_text or sg_text.isspace():
        return None
    if is_unsupported_symbol_font(sg_font, sg_text):
        return None

    gap = sg_bbox[0] - base_bbox[2]
    gap_ratio = gap / max(1.0, base_fs)
    if not (SCRIPT_GAP_MIN_RATIO <= gap_ratio <= SCRIPT_GAP_MAX_RATIO):
        return None
    if has_lead_space and gap > 0.20 * base_fs:
        return None

    sr_base = sg_fs / max(1.0, base_fs)
    sr_line = sg_fs / max(1.0, line_fs)
    if sr_base < SCRIPT_SIZE_RATIO_MIN or sr_base > SCRIPT_SIZE_RATIO_MAX or sr_line > SCRIPT_SIZE_RATIO_MAX:
        return None

    rise_ratio = (base_oy - sg_oy) / max(1.0, base_fs)
    drop_ratio = (sg_oy - base_oy) / max(1.0, base_fs)
    metrics = {
        "size_ratio": round(sr_base, 4),
        "horiz_gap_ratio": round(gap_ratio, 4),
        "baseline_offset_ratio": round(rise_ratio if rise_ratio > 0 else -drop_ratio, 4),
    }

    if (
        SUP_RISE_MIN_RATIO <= rise_ratio <= SUP_RISE_MAX_RATIO
        and sg_bbox[3] >= base_bbox[1] - 0.25 * base_fs
        and sg_bbox[3] <= base_bbox[3] + 0.05 * base_fs
    ):
        return ("sup", metrics)

    if (
        SUB_DROP_MIN_RATIO <= drop_ratio <= SUB_DROP_MAX_RATIO
        and sg_bbox[1] <= base_bbox[3] + 0.12 * base_fs
        and sg_bbox[1] >= base_bbox[1] - 0.05 * base_fs
    ):
        return ("sub", metrics)

    return None


def _extract_display_fraction_bars(
    hbars: Sequence[dict[str, Any]] | None,
    all_spans: Sequence[dict[str, Any]],
    line_fs: float,
) -> list[tuple[float, float, float]]:
    """Identify short horizontal fraction bars flanked above & below by non-space spans."""
    if not hbars:
        return []
    frac_reach = max(14.0, 1.45 * line_fs)
    pad_x = 0.25 * line_fs
    bars: list[tuple[float, float, float]] = []
    for item in hbars:
        if isinstance(item, tuple) and len(item) == 3:
            bx0, by, bx1 = float(item[0]), float(item[1]), float(item[2])
        else:
            rect = item.get("rect")
            if rect is None:
                continue
            bx0, by0, bx1, by1 = float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)
            if (by1 - by0) > max(3.5, 0.35 * line_fs):
                continue
            by = 0.5 * (by0 + by1)
        w = bx1 - bx0
        if not (max(3.0, 0.30 * line_fs) <= w <= max(140.0, 14.0 * line_fs)):
            continue
        has_ab = False
        has_bl = False
        for sp in all_spans:
            st = str(sp.get("text", "")).strip()
            sb = sp.get("bbox")
            if not st or not sb or len(sb) != 4:
                continue
            scx = 0.5 * (float(sb[0]) + float(sb[2]))
            scy = 0.5 * (float(sb[1]) + float(sb[3]))
            if not ((bx0 - pad_x) <= scx <= (bx1 + pad_x)):
                continue
            if 0.0 < (by - scy) <= frac_reach:
                has_ab = True
            elif 0.0 < (scy - by) <= frac_reach:
                has_bl = True
            if has_ab and has_bl:
                bars.append((bx0, by, bx1))
                break
    return bars


def _is_multi_letter_prose_word_span(sp: dict[str, Any], line_fs: float) -> bool:
    """Return True when span holds a multi-letter ordinary non-math word."""
    txt = str(sp.get("text", "")).strip()
    fn = str(sp.get("font", ""))
    if is_dedicated_math_font(fn):
        return False
    words = re.findall(r"[A-Za-z]{2,}", txt)
    for w in words:
        lw = w.lower()
        if lw in _KNOWN_MATH_FUNC_WORDS or lw in _COMMON_INLINE_MATH_ASCII:
            continue
        return True
    return False


def _prev_word_info(
    v_spans: Sequence[dict[str, Any]],
    base_idx: int,
    base_x0: float,
    max_dist: float,
    line_fs: float,
    base_prefix_text: str,
) -> tuple[str, bool] | None:
    """Return `(word_text, all_italic_font)` for the nearest preceding prose word."""
    # Check inside same span if prefix has a trailing word before trailing whitespace
    if base_prefix_text.strip():
        m = re.search(r"([A-Za-z0-9.,]+)\s+$", base_prefix_text)
        if m:
            fn = str(v_spans[base_idx].get("font", ""))
            return (m.group(1), has_font_name_italic_evidence(fn))
    for j in range(base_idx - 1, -1, -1):
        sp = v_spans[j]
        txt = str(sp.get("text", ""))
        st = txt.strip()
        if not st:
            continue
        if (base_x0 - float(sp["bbox"][2])) > max_dist:
            break
        m = re.search(r"([A-Za-z0-9.,]+)\s*$", st)
        if m:
            fn = str(sp.get("font", ""))
            return (m.group(1), has_font_name_italic_evidence(fn))
        break
    return None


def _next_word_info(
    v_spans: Sequence[dict[str, Any]],
    after_idx: int,
    right_x1: float,
    max_dist: float,
) -> tuple[str, bool] | None:
    """Return `(word_text, all_italic_font)` for the nearest following prose word."""
    for j in range(after_idx, len(v_spans)):
        sp = v_spans[j]
        st = str(sp.get("text", "")).strip()
        if not st:
            continue
        if (float(sp["bbox"][0]) - right_x1) > max_dist:
            break
        m = re.match(r"^\s*[,.;:)]*\s*([A-Za-z]+)", st)
        if m:
            fn = str(sp.get("font", ""))
            return (m.group(1), has_font_name_italic_evidence(fn))
        break
    return None


def _has_matching_close_in_spans(open_ch: str, v_spans: Sequence[dict[str, Any]], start_idx: int, after_tail: str = "") -> bool:
    close_ch = _OPEN_DELIMS[open_ch]
    depth = 1
    for ch in after_tail:
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return True
    for j in range(start_idx, len(v_spans)):
        for ch in str(v_spans[j].get("text", "")):
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return True
    return False


def _has_matching_open_in_spans(close_ch: str, v_spans: Sequence[dict[str, Any]], end_idx: int, before_head: str = "") -> bool:
    open_ch = _CLOSE_DELIMS[close_ch]
    depth = 1
    for ch in reversed(before_head):
        if ch == close_ch:
            depth += 1
        elif ch == open_ch:
            depth -= 1
            if depth == 0:
                return True
    for j in range(end_idx, -1, -1):
        for ch in reversed(str(v_spans[j].get("text", ""))):
            if ch == close_ch:
                depth += 1
            elif ch == open_ch:
                depth -= 1
                if depth == 0:
                    return True
    return False


def _has_math_context_neighbor(v_spans: Sequence[dict[str, Any]], idx: int, math_font_re: re.Pattern[str]) -> bool:
    """Return True when span `idx` sits next to math fonts or explicit relation/math symbols."""
    for j in (idx - 1, idx + 1):
        if 0 <= j < len(v_spans):
            sp = v_spans[j]
            fn = str(sp.get("font", ""))
            st = str(sp.get("text", "")).strip()
            if math_font_re.search(fn):
                return True
            if any(ch in _REL_CHARS or ch in "\u2297\u2298\u2295\u22c5\u00b7\u00d7\u2212\u2202\u2207\u2211\u220f\u222b\u221e" for ch in st):
                return True
    return False


def analyze_line_publisher_italic_c1(
    v_spans: Sequence[dict[str, Any]],
    *,
    all_spans: Sequence[dict[str, Any]],
    hbars: Sequence[dict[str, Any]] | None,
    base_y: float,
    body_font_size: float,
    prior_line_trailing_hyphen: bool = False,
    math_font_re: re.Pattern[str] | None = None,
) -> C1LineAnalysis:
    """Detect Stage 16 C1 publisher-italic variable+script terms and suppress Guard C false scripts."""
    if not v_spans:
        return C1LineAnalysis()

    mfont_re = math_font_re or re.compile(r"$^")
    n_sp = len(v_spans)
    line_fs = float(body_font_size) if body_font_size > 0.0 else 10.0
    word_gap_thresh = max(1.4, 0.22 * line_fs)
    frac_reach = max(14.0, 1.45 * line_fs)

    frac_bars = _extract_display_fraction_bars(hbars, all_spans, line_fs)
    suppressed_scripts: set[int] = set()

    # Check if >= 50% of non-barrier alphabetic main-size spans on the line lie directly over/under fraction bars
    if frac_bars:
        alpha_main = [
            (i, sp)
            for i, sp in enumerate(v_spans)
            if str(sp.get("text", "")).strip()
            and any(ch.isalpha() for ch in str(sp.get("text", "")))
            and not _is_multi_letter_prose_word_span(sp, line_fs)
            and _span_size(sp, line_fs) >= 0.80 * line_fs
        ]
        if len(alpha_main) >= 2:
            covered = sum(
                1
                for _, sp in alpha_main
                if any(
                    (bx0 - 0.25 * line_fs) <= 0.5 * (float(sp["bbox"][0]) + float(sp["bbox"][2])) <= (bx1 + 0.25 * line_fs)
                    and abs(by - 0.5 * (float(sp["bbox"][1]) + float(sp["bbox"][3]))) <= frac_reach
                    for bx0, by, bx1 in frac_bars
                )
            )
            if covered * 2 >= len(alpha_main):
                # Whole band is a display fraction numerator/denominator band: suppress loose non-math scripts
                for i, sp in enumerate(v_spans):
                    sz = _span_size(sp, line_fs)
                    fn = str(sp.get("font", ""))
                    st = str(sp.get("text", "")).strip()
                    if (
                        st
                        and sz <= line_fs * SCRIPT_SIZE_RATIO_MAX
                        and abs(_span_oy(sp) - base_y) >= 1.3
                        and not mfont_re.search(fn)
                        and st[0] not in _SIGN_CHARS
                    ):
                        suppressed_scripts.add(i)
                return C1LineAnalysis(seeded_runs=(), suppressed_nonmath_script_indices=frozenset(suppressed_scripts))

    seeded: list[C1SeededTerm] = []
    consumed_idx: set[int] = set()

    for idx in range(n_sp):
        if idx in consumed_idx:
            continue
        base_sp = v_spans[idx]
        raw_base = str(base_sp.get("text", ""))
        if not raw_base or raw_base.isspace():
            continue
        base_fn = str(base_sp.get("font", ""))
        base_fs = _span_size(base_sp, line_fs)
        base_oy = _span_oy(base_sp)

        if base_fs < 0.82 * line_fs:
            continue
        if is_dedicated_math_font(base_fn) or is_unsupported_symbol_font(base_fn, raw_base):
            continue

        # Support single-letter span ("X", " X") OR prose prefix + whitespace + single letter ("Let X")
        m_base = re.fullmatch(r"^(.*\s)?([A-Za-z])$", raw_base)
        if not m_base:
            # Check if multi-letter non-math word has an attached small script span right after it -> suppress footnote/multi-letter/ordinal script
            if idx + 1 < n_sp:
                nxt_sp = v_spans[idx + 1]
                nxt_st = str(nxt_sp.get("text", "")).strip()
                nxt_fn = str(nxt_sp.get("font", ""))
                nxt_sz = _span_size(nxt_sp, line_fs)
                if (
                    nxt_st
                    and not mfont_re.search(nxt_fn)
                    and nxt_sz <= line_fs * SCRIPT_SIZE_RATIO_MAX
                    and abs(_span_oy(nxt_sp) - base_y) >= 1.3
                    and nxt_st[0] not in _SIGN_CHARS
                    and (float(nxt_sp["bbox"][0]) - float(base_sp["bbox"][2])) <= 0.55 * base_fs
                    and not _has_math_context_neighbor(v_spans, idx + 1, mfont_re)
                ):
                    if re.search(r"[A-Za-z]{2,}$", raw_base.rstrip()):
                        suppressed_scripts.add(idx + 1)
            continue

        base_lead_prefix = m_base.group(1) or ""
        base_char = m_base.group(2)
        base_bbox = _trimmed_span_bbox(base_sp, lead_chars=len(base_lead_prefix), trail_chars=0)
        base_cx = 0.5 * (base_bbox[0] + base_bbox[2])
        base_cy = 0.5 * (base_bbox[1] + base_bbox[3])

        # Font-name italic evidence ONLY (never font_flags)
        has_italic_font = has_font_name_italic_evidence(base_fn)

        # Look for attached script span(s) immediately to the right of base_sp
        cand_scripts: list[tuple[int, str, dict[str, float], tuple[float, float, float, float], str, str]] = []
        j = idx + 1
        while j < n_sp:
            sp_j = v_spans[j]
            raw_j = str(sp_j.get("text", ""))
            if not raw_j or raw_j.isspace():
                if (float(sp_j["bbox"][2]) - base_bbox[2]) > 0.25 * base_fs:
                    break
                j += 1
                continue
            lead_sp_j = len(raw_j) - len(raw_j.lstrip())
            trail_sp_j = len(raw_j) - len(raw_j.rstrip())
            core_j = raw_j.strip()
            bb_j = _trimmed_span_bbox(sp_j, lead_chars=lead_sp_j, trail_chars=trail_sp_j)
            oy_j = _span_oy(sp_j)
            fs_j = _span_size(sp_j, line_fs)
            fn_j = str(sp_j.get("font", ""))
            if not cand_scripts:
                cls = _classify_script_geometry(
                    core_j,
                    bb_j,
                    oy_j,
                    fs_j,
                    fn_j,
                    base_bbox,
                    base_oy,
                    base_fs,
                    line_fs,
                    has_lead_space=(lead_sp_j > 0 or (j > idx + 1)),
                )
                if cls is None:
                    break
                cand_scripts.append((j, cls[0], cls[1], bb_j, core_j, raw_j[len(raw_j) - trail_sp_j :] if trail_sp_j else ""))
                if trail_sp_j > 0:
                    j += 1
                    break
                j += 1
            else:
                prev_idx, prev_kind, _, prev_bb, _, _ = cand_scripts[-1]
                prev_fs = _span_size(v_spans[prev_idx], line_fs)
                prev_oy = _span_oy(v_spans[prev_idx])
                gap_cont = bb_j[0] - prev_bb[2]
                if (
                    lead_sp_j == 0
                    and (SCRIPT_CONT_GAP_MIN_RATIO * prev_fs <= gap_cont <= SCRIPT_CONT_GAP_MAX_RATIO * prev_fs)
                    and abs(oy_j - prev_oy) <= SCRIPT_CONT_BASE_TOL_RATIO * prev_fs
                    and abs(fs_j - prev_fs) <= SCRIPT_CONT_SIZE_TOL_RATIO * prev_fs
                    and not is_unsupported_symbol_font(fn_j, core_j)
                ):
                    cand_scripts.append((j, prev_kind, cand_scripts[0][2], bb_j, core_j, raw_j[len(raw_j) - trail_sp_j :] if trail_sp_j else ""))
                    if trail_sp_j > 0:
                        j += 1
                        break
                    j += 1
                else:
                    break

        if not cand_scripts:
            continue

        script_indices = tuple(x[0] for x in cand_scripts)
        script_kind = cand_scripts[0][1]
        sg0_metrics = cand_scripts[0][2]
        script_text = "".join(x[4] for x in cand_scripts)
        rightmost_bb = cand_scripts[-1][3]
        script_tail_ws = cand_scripts[-1][5]

        def _suppress_if_isolated_prose_script() -> None:
            for si in script_indices:
                s_fn = str(v_spans[si].get("font", ""))
                s_txt = str(v_spans[si].get("text", "")).strip()
                if (
                    not mfont_re.search(s_fn)
                    and s_txt
                    and s_txt[0] not in _SIGN_CHARS
                    and not _has_math_context_neighbor(v_spans, si, mfont_re)
                ):
                    suppressed_scripts.add(si)

        if not has_italic_font:
            # Upright single-letter footnote / ordinal / unit? Suppress non-math prose scripts like 'a¹', '10 m²', 'n^th'
            all_digits_up = script_text.isascii() and script_text.isdigit()
            if script_kind == "sup" and all_digits_up and base_char in _SINGLE_LETTER_PROSE_WORDS:
                _suppress_if_isolated_prose_script()
            elif not (script_text.isascii() and script_text.isdigit()) and len(script_text) > 1:
                _suppress_if_isolated_prose_script()
            continue

        # Display fraction-bar proximity guard for this base glyph
        if frac_bars and any(
            (bx0 - 0.25 * line_fs) <= base_cx <= (bx1 + 0.25 * line_fs)
            and 0.0 < abs(by - base_cy) <= frac_reach
            for bx0, by, bx1 in frac_bars
        ):
            _suppress_if_isolated_prose_script()
            continue

        # Raw nearby span dual-script & stray-script check across ALL spans in block (never hide k under A^H/A^T!)
        def _span_identity_key(sp: dict[str, Any]) -> tuple[Any, ...]:
            sbb = sp.get("bbox") or (0.0, 0.0, 0.0, 0.0)
            return (
                str(sp.get("text", "")),
                str(sp.get("font", "")),
                tuple(round(float(c), 3) for c in sbb),
            )

        span_obj_ids = {id(v_spans[idx])} | {id(v_spans[si]) for si in script_indices}
        own_span_keys = {_span_identity_key(v_spans[idx])} | {_span_identity_key(v_spans[si]) for si in script_indices}
        raw_x_lo = base_bbox[2] - 0.18 * base_fs
        raw_x_hi = rightmost_bb[2] + 0.25 * base_fs
        raw_y_tol = 1.25 * base_fs
        has_raw_nearby_script = False
        for rsp in all_spans:
            if id(rsp) in span_obj_ids or _span_identity_key(rsp) in own_span_keys:
                continue
            r_txt = str(rsp.get("text", "")).strip()
            r_bb = rsp.get("bbox")
            if not r_txt or not r_bb or len(r_bb) != 4:
                continue
            rbb = (float(r_bb[0]), float(r_bb[1]), float(r_bb[2]), float(r_bb[3]))
            rcy = 0.5 * (rbb[1] + rbb[3])
            if rbb[2] < raw_x_lo or rbb[0] > raw_x_hi or abs(rcy - base_cy) > raw_y_tol:
                continue
            roy = _span_oy(rsp)
            rfs = _span_size(rsp, line_fs)
            rfn = str(rsp.get("font", ""))
            raw_r = str(rsp.get("text", ""))
            r_lead = raw_r[0].isspace() if raw_r else False
            if _classify_script_geometry(r_txt, rbb, roy, rfs, rfn, base_bbox, base_oy, base_fs, line_fs, has_lead_space=r_lead) is not None:
                has_raw_nearby_script = True
                break
            if (
                (base_bbox[2] - 0.18 * base_fs) <= rbb[0] <= (rightmost_bb[2] + 0.12 * base_fs)
                and rfs <= 0.88 * line_fs
                and (r_txt[0] in _SIGN_CHARS or abs(rcy - base_cy) <= 0.85 * base_fs)
            ):
                has_raw_nearby_script = True
                break

        if has_raw_nearby_script:
            _suppress_if_isolated_prose_script()
            continue

        # Validate script text whitelist: NO signs, NO symbols, ONLY unsigned ASCII digits OR single ASCII letter
        if any(c in _SIGN_CHARS for c in script_text):
            continue
        all_digits = script_text.isascii() and script_text.isdigit()
        single_letter = len(script_text) == 1 and script_text.isascii() and script_text.isalpha()
        if not (all_digits or single_letter):
            _suppress_if_isolated_prose_script()
            continue

        # Left boundary check
        left_pass = False
        left_kind = ""
        left_neighbor_idx: int | None = None
        if base_lead_prefix:
            # Explicit trailing whitespace inside same span right before base_char
            if base_lead_prefix[-1].isspace():
                left_pass = True
                left_kind = "whitespace"
        else:
            li = idx - 1
            while li >= 0 and not str(v_spans[li].get("text", "")):
                li -= 1
            if li < 0:
                if not prior_line_trailing_hyphen:
                    left_pass = True
                    left_kind = "line_start"
            else:
                left_neighbor_idx = li
                lsp = v_spans[li]
                lraw = str(lsp.get("text", ""))
                if lraw[-1].isspace():
                    left_pass = True
                    left_kind = "whitespace"
                else:
                    lgap = base_bbox[0] - float(lsp["bbox"][2])
                    lchar = lraw[-1]
                    if lgap >= word_gap_thresh:
                        left_pass = True
                        left_kind = "whitespace"
                    elif lchar.isalnum():
                        left_pass = False
                    elif lchar in _NON_BRIDGEABLE_PUNCT:
                        left_pass = True
                        left_kind = "punctuation"
                    elif lchar in _OPEN_DELIMS:
                        tail_after = str(v_spans[script_indices[-1] + 1].get("text", "")) if (script_indices[-1] + 1) < n_sp else ""
                        if _has_matching_close_in_spans(lchar, v_spans, script_indices[-1] + 2 if tail_after else script_indices[-1] + 1, after_tail=tail_after):
                            left_pass = True
                            left_kind = "open_delim"
                    elif lchar in _REL_CHARS:
                        flank_ok = len(lraw.rstrip()) >= 2 or (li > 0 and str(v_spans[li - 1].get("text", "")).strip() != "")
                        if flank_ok:
                            left_pass = True
                            left_kind = "relation"

        if not left_pass:
            _suppress_if_isolated_prose_script()
            continue

        # Right boundary check
        right_pass = False
        right_kind = ""
        after_script_idx = script_indices[-1] + 1
        if script_tail_ws:
            right_pass = True
            right_kind = "whitespace"
        else:
            ri = after_script_idx
            while ri < n_sp and not str(v_spans[ri].get("text", "")):
                ri += 1
            if ri >= n_sp:
                right_pass = True
                right_kind = "line_end"
            else:
                rsp = v_spans[ri]
                rraw = str(rsp.get("text", ""))
                rgap = float(rsp["bbox"][0]) - rightmost_bb[2]
                if rraw[0].isspace() or rgap >= word_gap_thresh:
                    right_pass = True
                    right_kind = "whitespace"
                else:
                    rchar = rraw[0]
                    if rchar.isalnum():
                        right_pass = False
                    elif rchar in _NON_BRIDGEABLE_PUNCT:
                        right_pass = True
                        right_kind = "punctuation"
                    elif rchar in _CLOSE_DELIMS:
                        head_before = base_lead_prefix
                        if _has_matching_open_in_spans(rchar, v_spans, left_neighbor_idx if left_neighbor_idx is not None else idx - 1, before_head=head_before):
                            right_pass = True
                            right_kind = "close_delim"
                    elif rchar in (",", "."):
                        after_punct = rraw[1:]
                        if after_punct:
                            if after_punct[0].isspace() or after_punct[0] in _SENTENCE_TRAIL_CLOSERS:
                                right_pass = True
                                right_kind = f"trailing_{rchar}"
                        else:
                            nxt_i = ri + 1
                            while nxt_i < n_sp and not str(v_spans[nxt_i].get("text", "")):
                                nxt_i += 1
                            if nxt_i >= n_sp:
                                right_pass = True
                                right_kind = f"trailing_{rchar}"
                            else:
                                nxt_sp2 = v_spans[nxt_i]
                                nraw2 = str(nxt_sp2.get("text", ""))
                                ngap2 = float(nxt_sp2["bbox"][0]) - float(rsp["bbox"][2])
                                if (nraw2 and (nraw2[0].isspace() or nraw2[0] in _SENTENCE_TRAIL_CLOSERS)) or ngap2 >= word_gap_thresh:
                                    right_pass = True
                                    right_kind = f"trailing_{rchar}"
                    elif rchar in _REL_CHARS:
                        flank_r = len(rraw.strip()) >= 2 or (ri + 1 < n_sp and str(v_spans[ri + 1].get("text", "")).strip() != "")
                        if flank_r:
                            right_pass = True
                            right_kind = "relation"

        if not right_pass:
            _suppress_if_isolated_prose_script()
            continue

        # Isolated single-term line (both line_start and line_end missing) -> fail-closed
        if left_kind == "line_start" and right_kind == "line_end":
            continue

        # Guard C context safeguards
        # 1. Single-letter English word footnote (`a^1`, `A^2`, `I^1`)
        if script_kind == "sup" and all_digits and base_char in _SINGLE_LETTER_PROSE_WORDS:
            if not (left_kind in ("open_delim", "relation") or right_kind in ("close_delim", "relation")):
                _suppress_if_isolated_prose_script()
                continue

        # 2. All-italic prose / epigraph / emphasis footnote guard
        prev_w = _prev_word_info(v_spans, idx, base_bbox[0], 4.0 * line_fs, line_fs, base_lead_prefix)
        next_w = _next_word_info(v_spans, after_script_idx, rightmost_bb[2], 4.0 * line_fs)
        if script_kind == "sup" and all_digits and left_kind not in ("open_delim", "relation") and right_kind not in ("close_delim", "relation"):
            left_it = prev_w is not None and prev_w[1]
            right_it = next_w is not None and next_w[1]
            if (left_it and right_it) or (left_it and next_w is None) or (right_it and prev_w is None):
                _suppress_if_isolated_prose_script()
                continue

        # 3. Caption / figure / table label guard (`Figure A_1`, `Table B_2`)
        prev_cap = _prev_word_info(v_spans, idx, base_bbox[0], 2.5 * line_fs, line_fs, base_lead_prefix)
        if prev_cap is not None and prev_cap[0].lower().rstrip(".") in {w.rstrip(".") for w in _CAPTION_LABEL_WORDS}:
            _suppress_if_isolated_prose_script()
            continue

        # 4. Italicized physical unit exponent guard (`10 m^2`)
        if script_kind == "sup" and all_digits and base_char in _SINGLE_LETTER_UNIT_NAMES:
            prev_num = _prev_word_info(v_spans, idx, base_bbox[0], 1.5 * line_fs, line_fs, base_lead_prefix)
            if prev_num is not None and any(c.isdigit() for c in prev_num[0]) and all(c.isdigit() or c in ".," for c in prev_num[0]):
                _suppress_if_isolated_prose_script()
                continue

        # Format exact Typst via existing ScriptNode conventions (no MathIR schema change)
        base_typ = f"bold({base_char})" if _is_bold_italic_font(base_fn) else base_char
        sep = "_" if script_kind == "sub" else "^"
        script_typ = script_text if len(script_text) == 1 else f"({script_text})"
        typst_expr = f"{base_typ}{sep}{script_typ}"
        fallback_txt = f"{base_char}{sep}{script_text}"
        run_bb = (
            min(base_bbox[0], *(float(v_spans[si]["bbox"][0]) for si in script_indices)),
            min(base_bbox[1], *(float(v_spans[si]["bbox"][1]) for si in script_indices)),
            max(base_bbox[2], rightmost_bb[2]),
            max(base_bbox[3], *(float(v_spans[si]["bbox"][3]) for si in script_indices)),
        )
        seeded.append(
            C1SeededTerm(
                base_idx=idx,
                end_idx=script_indices[-1] + 1,
                script_indices=script_indices,
                base_char=base_char,
                script_text=script_text,
                script_kind=script_kind,
                typst_expr=typst_expr,
                fallback_text=fallback_txt,
                base_lead_prefix=base_lead_prefix,
                tail_ws=script_tail_ws,
                run_bbox=run_bb,
                evidence={
                    "base_font": base_fn,
                    "script_fonts": [str(v_spans[si].get("font", "")) for si in script_indices],
                    "size_ratio": sg0_metrics["size_ratio"],
                    "horiz_gap_ratio": sg0_metrics["horiz_gap_ratio"],
                    "baseline_offset_ratio": sg0_metrics["baseline_offset_ratio"],
                    "left_boundary": left_kind,
                    "right_boundary": right_kind,
                },
            )
        )
        consumed_idx.add(idx)
        consumed_idx.update(script_indices)

    return C1LineAnalysis(
        seeded_runs=tuple(seeded),
        suppressed_nonmath_script_indices=frozenset(suppressed_scripts),
    )


__all__ = [
    "C1LineAnalysis",
    "C1SeededTerm",
    "SCRIPT_CONT_BASE_TOL_RATIO",
    "SCRIPT_CONT_GAP_MAX_RATIO",
    "SCRIPT_CONT_GAP_MIN_RATIO",
    "SCRIPT_CONT_SIZE_TOL_RATIO",
    "SCRIPT_GAP_MAX_RATIO",
    "SCRIPT_GAP_MIN_RATIO",
    "SCRIPT_SIZE_RATIO_MAX",
    "SCRIPT_SIZE_RATIO_MIN",
    "SUB_DROP_MAX_RATIO",
    "SUB_DROP_MIN_RATIO",
    "SUP_RISE_MAX_RATIO",
    "SUP_RISE_MIN_RATIO",
    "analyze_line_publisher_italic_c1",
    "has_font_name_italic_evidence",
    "is_dedicated_math_font",
    "is_unsupported_symbol_font",
    "normalize_font_name",
]
