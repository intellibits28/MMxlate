"""Isolated Stage 16 C1 publisher-italic single-letter variable+script inline seeding.

Implements Revised2 specification Primary A + Guard C strictly inside the isolated
PoC layer without modifying MathIR v1.0, structure builders, or production modules.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Sequence

from processors.math_extraction_poc.font_registry import (
    is_dedicated_math_font,
    is_unsupported_symbol_font,
    normalize_font_name,
)
from processors.math_extraction_poc.models import (
    DecisionOutcome,
    ExtractionDecision,
    GlyphBox,
    MathRegionCandidate,
    VectorLine,
    union_bboxes,
)


# ---------------------------------------------------------------------------
# Gate U1: Pre-existing diagnostic geometry constants (NEVER tuned on holdout)
# Grounded in geometry.py (`is_small_script`, `_is_valid_inline_script_attachment`)
# and builder.py (`_looks_like_superscript`, `_looks_like_subscript`).
# ---------------------------------------------------------------------------
SCRIPT_SIZE_RATIO_MIN = 0.35
SCRIPT_SIZE_RATIO_MAX = 0.88
SCRIPT_GAP_MIN_RATIO = -0.18
SCRIPT_GAP_MAX_RATIO = 0.55
SUP_RISE_MIN_RATIO = 0.16
SUP_RISE_MAX_RATIO = 0.85
SUB_DROP_MIN_RATIO = 0.12
SUB_DROP_MAX_RATIO = 0.65

SCRIPT_CONT_GAP_MIN_RATIO = -0.12
SCRIPT_CONT_GAP_MAX_RATIO = 0.35
SCRIPT_CONT_BASE_TOL_RATIO = 0.15
SCRIPT_CONT_SIZE_TOL_RATIO = 0.12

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

# Font-name italic regexes (Spec §3: NEVER use PDF font_flags / GlyphBox.is_italic)
_ITALIC_SUBSTRING_RE = re.compile(r"(italic|oblique|slant|kursiv)")
_ITALIC_TOKEN_RE = re.compile(r"(?:^|[-_.,\s])(it|ital|ita|obl|sl|ti|bi|mi|i)(?:$|[-_.,\s0-9])")
_ITALIC_TEX_PS_RE = re.compile(
    r"(?:^|[-_.,\s])(cmti|sfti|ptmri|ptmbi|phvro|phvbo|pcrro|pplri|pplbi|pncri|pbkdi|putri|pagko|pzcmi|utmri|qtmri|lmti)"
)
_ITALIC_WEIGHT_SUFFIX_RE = re.compile(
    r"(?:bold|reg|regu|regular|book|med|medium|demi|semi|light|roman|pro|mt|bq|std)(?:it|ital|ita|obl|sl)(?:mt|ot|ps|std|pro|bq|\d+)?$"
)
_ITALIC_CAMEL_RE = re.compile(r"[a-z0-9](?:It|Ital|Italic|Obl|Oblique|Slant)(?:[A-Z0-9]|$)")


def has_font_name_italic_evidence(font_name: str) -> bool:
    """Return True iff normalized font_name carries explicit italic/oblique token evidence.

    Excludes dedicated math fonts, unsupported symbol fonts, and ignores PDF font_flags.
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


def _classify_script_glyph(
    sg: GlyphBox,
    base: GlyphBox,
    band_fs: float,
) -> tuple[str, dict[str, float]] | None:
    """Classify sg as 'sup' or 'sub' relative to base using Gate U1 diagnostic ratios."""
    if not sg.text or sg.text.isspace():
        return None
    if is_unsupported_symbol_font(sg.font_name, sg.text):
        return None
    gap = sg.x0 - base.x1
    gap_ratio = gap / max(1.0, base.font_size)
    if not (SCRIPT_GAP_MIN_RATIO <= gap_ratio <= SCRIPT_GAP_MAX_RATIO):
        return None
    if sg.explicit_space_before and gap > 0.20 * base.font_size:
        return None

    size_ratio_base = sg.font_size / max(1.0, base.font_size)
    size_ratio_band = sg.font_size / max(1.0, band_fs)
    if size_ratio_base < SCRIPT_SIZE_RATIO_MIN or size_ratio_base > SCRIPT_SIZE_RATIO_MAX or size_ratio_band > SCRIPT_SIZE_RATIO_MAX:
        return None

    rise_ratio = (base.baseline_y - sg.baseline_y) / max(1.0, base.font_size)
    drop_ratio = (sg.baseline_y - base.baseline_y) / max(1.0, base.font_size)
    metrics = {
        "size_ratio": round(size_ratio_base, 4),
        "horiz_gap_ratio": round(gap_ratio, 4),
        "baseline_offset_ratio": round(rise_ratio if rise_ratio > 0 else -drop_ratio, 4),
    }

    if (
        SUP_RISE_MIN_RATIO <= rise_ratio <= SUP_RISE_MAX_RATIO
        and sg.y1 >= base.y0 - 0.25 * base.font_size
        and sg.y1 <= base.y1 + 0.05 * base.font_size
    ):
        return ("sup", metrics)

    if (
        SUB_DROP_MIN_RATIO <= drop_ratio <= SUB_DROP_MAX_RATIO
        and sg.y0 <= base.y1 + 0.12 * base.font_size
        and sg.y0 >= base.y0 - 0.05 * base.font_size
    ):
        return ("sub", metrics)

    return None


def _is_script_continuation(sg: GlyphBox, prev_sg: GlyphBox, kind: str) -> bool:
    if not sg.text or sg.text.isspace():
        return False
    if is_unsupported_symbol_font(sg.font_name, sg.text):
        return False
    gap = sg.x0 - prev_sg.x1
    pfs = max(1.0, prev_sg.font_size)
    if not (SCRIPT_CONT_GAP_MIN_RATIO * pfs <= gap <= SCRIPT_CONT_GAP_MAX_RATIO * pfs):
        return False
    if sg.explicit_space_before and gap > 0.15 * pfs:
        return False
    if abs(sg.baseline_y - prev_sg.baseline_y) > SCRIPT_CONT_BASE_TOL_RATIO * pfs:
        return False
    if abs(sg.font_size - prev_sg.font_size) > SCRIPT_CONT_SIZE_TOL_RATIO * pfs:
        return False
    return True


def _has_matching_close_delim(
    open_ch: str,
    band_sorted: Sequence[GlyphBox],
    start_pos: int,
    exclude_ids: set[str],
) -> bool:
    target_close = _OPEN_DELIMS[open_ch]
    depth = 1
    for j in range(start_pos, len(band_sorted)):
        g = band_sorted[j]
        if g.glyph_id in exclude_ids:
            continue
        if g.text == open_ch:
            depth += 1
        elif g.text == target_close:
            depth -= 1
            if depth == 0:
                return True
    return False


def _has_matching_open_delim(
    close_ch: str,
    band_sorted: Sequence[GlyphBox],
    end_pos: int,
    exclude_ids: set[str],
) -> bool:
    target_open = _CLOSE_DELIMS[close_ch]
    depth = 1
    for j in range(end_pos, -1, -1):
        g = band_sorted[j]
        if g.glyph_id in exclude_ids:
            continue
        if g.text == close_ch:
            depth += 1
        elif g.text == target_open:
            depth -= 1
            if depth == 0:
                return True
    return False


def _is_math_atom_or_delim(g: GlyphBox, barriers: set[str] | frozenset[str]) -> bool:
    if g.glyph_id in barriers or not g.text or g.text.isspace():
        return False
    if g.is_math_font:
        return True
    ch = g.text[0]
    return ch.isalnum() or ch in _OPEN_DELIMS or ch in _CLOSE_DELIMS or ch in _OP_CHARS or ch in _REL_CHARS


def _collect_adjacent_word(
    band_sorted: Sequence[GlyphBox],
    anchor_pos: int | None,
    direction: int,
    word_gap_thresh: float,
    band_fs: float,
) -> tuple[str, list[GlyphBox]]:
    """Collect a contiguous token ending/starting at anchor_pos for context guards."""
    if anchor_pos is None or anchor_pos < 0 or anchor_pos >= len(band_sorted):
        return ("", [])
    tokens: list[GlyphBox] = [band_sorted[anchor_pos]]
    cur = anchor_pos
    while 0 <= (cur + direction) < len(band_sorted):
        nxt_pos = cur + direction
        cur_g = band_sorted[cur]
        nxt_g = band_sorted[nxt_pos]
        if not nxt_g.text or nxt_g.text.isspace():
            break
        if direction < 0:
            gap = cur_g.x0 - nxt_g.x1
            has_space = cur_g.explicit_space_before
        else:
            gap = nxt_g.x0 - cur_g.x1
            has_space = nxt_g.explicit_space_before
        if has_space or gap > max(word_gap_thresh, 0.22 * band_fs):
            break
        if abs(nxt_g.baseline_y - cur_g.baseline_y) > 0.35 * band_fs:
            break
        if not (nxt_g.text.isalnum() or nxt_g.text in (".", "-", "_")):
            break
        tokens.append(nxt_g)
        cur = nxt_pos
    if direction < 0:
        tokens.reverse()
    return ("".join(g.text for g in tokens), tokens)


def _prev_barrier_word_before(
    band_sorted: Sequence[GlyphBox],
    base_pos: int,
    barriers: set[str] | frozenset[str],
    word_gap_thresh: float,
    band_fs: float,
    max_dist: float,
    base_x0: float,
) -> tuple[str, list[GlyphBox]] | None:
    for j in range(base_pos - 1, -1, -1):
        g = band_sorted[j]
        if base_x0 - g.x1 > max_dist:
            break
        if g.glyph_id in barriers and g.text.isalpha():
            return _collect_adjacent_word(band_sorted, j, -1, word_gap_thresh, band_fs)
    return None


def _next_barrier_word_after(
    band_sorted: Sequence[GlyphBox],
    after_pos: int,
    barriers: set[str] | frozenset[str],
    word_gap_thresh: float,
    band_fs: float,
    max_dist: float,
    right_x1: float,
) -> tuple[str, list[GlyphBox]] | None:
    for j in range(after_pos, len(band_sorted)):
        g = band_sorted[j]
        if g.x0 - right_x1 > max_dist:
            break
        if g.glyph_id in barriers and g.text.isalpha():
            return _collect_adjacent_word(band_sorted, j, 1, word_gap_thresh, band_fs)
    return None


def extract_publisher_italic_inline_candidates(
    band_sorted: Sequence[GlyphBox],
    all_column_glyphs: Sequence[GlyphBox],
    *,
    barriers: set[str] | frozenset[str],
    all_prose_barrier_ids: set[str] | frozenset[str],
    consumed_ids: set[str],
    band_fs: float,
    line_word_space: float | None,
    page_number: int,
    column_index: int,
    start_seq: int,
    is_owned_other_fn: Callable[[GlyphBox], bool],
    select_line_context_fn: Callable[[Sequence[GlyphBox], Sequence[GlyphBox], float], tuple[GlyphBox, ...]],
    prior_band_trailing_hyphen: bool = False,
    active_frac_bars: dict[str, tuple[VectorLine, int, tuple[GlyphBox, ...]]] | None = None,
    band_is_prose: dict[int, bool] | None = None,
    col_lines: Sequence[VectorLine] = (),
) -> tuple[list[MathRegionCandidate], set[str]]:
    """Seed standalone publisher-italic single-letter variable+script terms fail-closed."""
    if not band_sorted:
        return ([], set())

    frac_reach_tol = max(14.0, 1.45 * band_fs)
    display_frac_bar_ids: set[str] = {
        vl.line_id
        for vl, owner_b, _ in (active_frac_bars or {}).values()
        if not (band_is_prose or {}).get(owner_b, False)
    }
    display_frac_bars: list[VectorLine] = [
        vl
        for vl, owner_b, _ in (active_frac_bars or {}).values()
        if vl.line_id in display_frac_bar_ids
    ]
    # Also detect horizontal fraction bars directly via col_lines even when active_frac_bars
    # skipped a wider denominator/numerator band (e.g. partial numerator A_k over a fraction bar).
    for vl in col_lines:
        if vl.line_id in display_frac_bar_ids:
            continue
        if (
            vl.orientation == "horizontal"
            and vl.aspect_ratio >= 2.5
            and max(3.0, 0.30 * band_fs) <= vl.width <= max(140.0, 14.0 * band_fs)
            and vl.effective_thickness <= max(3.5, 0.35 * band_fs)
        ):
            pad_x = 0.25 * band_fs
            has_ab = False
            has_bl = False
            for g in all_column_glyphs:
                if not g.text or g.text.isspace():
                    continue
                if not ((vl.x0 - pad_x) <= g.cx <= (vl.x1 + pad_x)):
                    continue
                if 0.0 < (vl.cy - g.cy) <= frac_reach_tol:
                    has_ab = True
                elif 0.0 < (g.cy - vl.cy) <= frac_reach_tol:
                    has_bl = True
                if has_ab and has_bl:
                    display_frac_bars.append(vl)
                    display_frac_bar_ids.add(vl.line_id)
                    break

    if display_frac_bars:
        non_barrier_alpha = [
            g
            for g in band_sorted
            if g.glyph_id not in barriers and g.text and g.text.isalpha()
        ]
        if len(non_barrier_alpha) >= 2:
            covered_by_disp_bar = sum(
                1
                for g in non_barrier_alpha
                if any(
                    (vl.x0 - 0.25 * band_fs) <= g.cx <= (vl.x1 + 0.25 * band_fs)
                    and abs(vl.cy - g.cy) <= frac_reach_tol
                    for vl in display_frac_bars
                )
            )
            if covered_by_disp_bar * 2 >= len(non_barrier_alpha):
                return ([], set())

    word_gap_thresh = (
        max(1.2, min(line_word_space, 0.28 * band_fs))
        if line_word_space is not None
        else max(1.4, 0.22 * band_fs)
    )
    band_index_by_id = {g.glyph_id: i for i, g in enumerate(band_sorted)}
    local_consumed: set[str] = set()
    candidates: list[MathRegionCandidate] = []
    seq = start_seq

    by0 = min(g.y0 for g in band_sorted)
    by1 = max(g.y1 for g in band_sorted)

    for idx, base_g in enumerate(band_sorted):
        if base_g.glyph_id in consumed_ids or base_g.glyph_id in local_consumed:
            continue
        if base_g.glyph_id in barriers or base_g.is_math_font:
            continue
        if is_unsupported_symbol_font(base_g.font_name, base_g.text):
            continue
        if is_owned_other_fn(base_g):
            continue
        if len(base_g.text) != 1 or not (base_g.text.isascii() and base_g.text.isalpha()):
            continue
        if base_g.font_size < 0.82 * band_fs:
            continue
        if not has_font_name_italic_evidence(base_g.font_name):
            continue
        if display_frac_bars and any(
            (vl.x0 - 0.25 * band_fs) <= base_g.cx <= (vl.x1 + 0.25 * band_fs)
            and 0.0 < abs(vl.cy - base_g.cy) <= frac_reach_tol
            for vl in display_frac_bars
        ):
            continue

        # Gather script attachment candidates from both in-band and vertical-neighbor column glyphs
        cand_map: dict[str, GlyphBox] = {}
        for j in range(idx + 1, len(band_sorted)):
            cg = band_sorted[j]
            if cg.glyph_id in consumed_ids or cg.glyph_id in local_consumed or cg.glyph_id in barriers:
                continue
            if cg.x0 > base_g.x1 + 2.5 * base_g.font_size:
                break
            if is_owned_other_fn(cg):
                continue
            cand_map[cg.glyph_id] = cg

        for cg in all_column_glyphs:
            if cg.glyph_id == base_g.glyph_id or cg.glyph_id in cand_map:
                continue
            if cg.glyph_id in consumed_ids or cg.glyph_id in local_consumed or cg.glyph_id in barriers or cg.glyph_id in all_prose_barrier_ids:
                continue
            if base_g.block_id is not None and cg.block_id is not None and cg.block_id != base_g.block_id:
                continue
            if cg.x1 < base_g.x0 or cg.x0 > base_g.x1 + 2.5 * base_g.font_size:
                continue
            if cg.y1 < by0 - 0.55 * band_fs or cg.y0 > by1 + 0.55 * band_fs:
                continue
            if is_owned_other_fn(cg):
                continue
            cand_map[cg.glyph_id] = cg

        cand_list = sorted(cand_map.values(), key=lambda g: (g.x0, g.cy))
        sup_direct: list[tuple[GlyphBox, dict[str, float]]] = []
        sub_direct: list[tuple[GlyphBox, dict[str, float]]] = []
        for sg in cand_list:
            cls = _classify_script_glyph(sg, base_g, band_fs)
            if cls is not None:
                sk, metrics = cls
                if sk == "sup":
                    sup_direct.append((sg, metrics))
                else:
                    sub_direct.append((sg, metrics))

        # Must have a single unambiguous initial script role (no dual-script, Spec Correction #3)
        if sup_direct and sub_direct:
            continue
        direct_list = sup_direct if sup_direct else sub_direct
        script_kind = "sup" if sup_direct else "sub"
        if len(direct_list) != 1:
            continue

        sg0, sg0_metrics = direct_list[0]
        script_glyphs: list[GlyphBox] = [sg0]
        # Extend contiguous script run BEFORE validating characters so multi-letter ordinals (n^th) fail cleanly
        prev_sg = sg0
        for sg in cand_list:
            if sg.glyph_id == prev_sg.glyph_id or sg.x0 < prev_sg.x0:
                continue
            if sg.glyph_id in {x.glyph_id for x in script_glyphs}:
                continue
            if _is_script_continuation(sg, prev_sg, script_kind):
                script_glyphs.append(sg)
                prev_sg = sg

        # Check for dual-script or stray sign/operator glyph overlapping near the script horizontal span,
        # or uncaptured off-band small glyph tightly attached immediately after rightmost_script.
        rightmost_script = script_glyphs[-1]
        has_dual_or_stray_overlay = any(
            cg.glyph_id != base_g.glyph_id
            and cg.glyph_id not in {x.glyph_id for x in script_glyphs}
            and cg.text
            and not cg.text.isspace()
            and (
                (
                    (base_g.x1 - 0.18 * base_g.font_size) <= cg.x0 <= (rightmost_script.x1 + 0.12 * base_g.font_size)
                    and (
                        cg.text in _SIGN_CHARS
                        or abs(cg.cy - base_g.cy) <= 0.85 * base_g.font_size
                    )
                    and cg.font_size <= 0.88 * band_fs
                )
                or (
                    0.0 <= (cg.x0 - rightmost_script.x1) <= 0.55 * rightmost_script.font_size
                    and not (cg.explicit_space_before and (cg.x0 - rightmost_script.x1) > 0.15 * rightmost_script.font_size)
                    and abs(cg.baseline_y - rightmost_script.baseline_y) <= 0.25 * rightmost_script.font_size
                    and cg.font_size <= 0.88 * band_fs
                    and (cg.text.isalnum() or cg.text in _SIGN_CHARS)
                )
            )
            for cg in cand_list
        )
        if has_dual_or_stray_overlay:
            continue

        # Validate script text whitelist: NO signs, NO symbols, only unsigned digits OR single ASCII letter
        script_texts = [g.text for g in script_glyphs]
        if any(t in _SIGN_CHARS or len(t) != 1 for t in script_texts):
            continue
        all_digits = all(t.isascii() and t.isdigit() for t in script_texts)
        single_ascii_letter = len(script_texts) == 1 and script_texts[0].isascii() and script_texts[0].isalpha()
        if not (all_digits or single_ascii_letter):
            continue

        script_id_set = {g.glyph_id for g in script_glyphs}
        span_ids = {base_g.glyph_id} | script_id_set

        # Safeguard against hidden dual-script / stray script glyphs across other bands,
        # blocks, consumed sets, or fraction ownership before single-script acceptance.
        raw_x_lo = base_g.x1 - 0.18 * base_g.font_size
        raw_x_hi = rightmost_script.x1 + 0.25 * base_g.font_size
        raw_y_tol = 1.25 * base_g.font_size
        has_raw_nearby_script = False
        for rg in all_column_glyphs:
            if rg.glyph_id in span_ids or not rg.text or rg.text.isspace():
                continue
            if rg.x1 < raw_x_lo or rg.x0 > raw_x_hi:
                continue
            if abs(rg.cy - base_g.cy) > raw_y_tol:
                continue
            if _classify_script_glyph(rg, base_g, band_fs) is not None:
                has_raw_nearby_script = True
                break
            if (
                (base_g.x1 - 0.18 * base_g.font_size) <= rg.x0 <= (rightmost_script.x1 + 0.12 * base_g.font_size)
                and rg.font_size <= 0.88 * band_fs
                and (
                    rg.text in _SIGN_CHARS
                    or abs(rg.cy - base_g.cy) <= 0.85 * base_g.font_size
                )
            ):
                has_raw_nearby_script = True
                break
            if (
                0.0 <= (rg.x0 - rightmost_script.x1) <= 0.55 * rightmost_script.font_size
                and not (rg.explicit_space_before and (rg.x0 - rightmost_script.x1) > 0.15 * rightmost_script.font_size)
                and abs(rg.baseline_y - rightmost_script.baseline_y) <= 0.25 * rightmost_script.font_size
                and rg.font_size <= 0.88 * band_fs
                and (rg.text.isalnum() or rg.text in _SIGN_CHARS)
            ):
                has_raw_nearby_script = True
                break
        if has_raw_nearby_script:
            continue

        # Find immediate left neighbor in band_sorted before base_g
        left_pos: int | None = None
        for li in range(idx - 1, -1, -1):
            if band_sorted[li].glyph_id not in span_ids:
                left_pos = li
                break
        left_g = band_sorted[left_pos] if left_pos is not None else None

        # Find immediate right neighbor in band_sorted after rightmost script glyph
        max_script_band_idx = max(
            [idx] + [band_index_by_id[sg.glyph_id] for sg in script_glyphs if sg.glyph_id in band_index_by_id]
        )
        right_pos: int | None = None
        for ri in range(idx + 1, len(band_sorted)):
            rg = band_sorted[ri]
            if rg.glyph_id in span_ids:
                continue
            if ri > max_script_band_idx or rg.x0 >= rightmost_script.x1 - 0.25 * band_fs:
                right_pos = ri
                break
        right_g = band_sorted[right_pos] if right_pos is not None else None

        # Adjacent alphanumeric / multi-letter word guard (both left and right)
        if left_g is not None and not base_g.explicit_space_before and (base_g.x0 - left_g.x1) <= word_gap_thresh:
            if left_g.text.isalnum():
                continue
        if right_g is not None and not right_g.explicit_space_before and (right_g.x0 - rightmost_script.x1) <= word_gap_thresh:
            if right_g.text.isalnum():
                continue

        # Left boundary operational check (Revised2 table)
        left_pass = False
        left_kind = ""
        if left_g is None:
            if not prior_band_trailing_hyphen:
                left_pass = True
                left_kind = "line_start"
        else:
            left_gap = base_g.x0 - left_g.x1
            if base_g.explicit_space_before or left_gap >= word_gap_thresh:
                left_pass = True
                left_kind = "whitespace"
            elif left_g.text in _NON_BRIDGEABLE_PUNCT:
                left_pass = True
                left_kind = "punctuation"
            elif left_g.text in _OPEN_DELIMS:
                r_scan_start = right_pos if right_pos is not None else len(band_sorted)
                if _has_matching_close_delim(left_g.text, band_sorted, r_scan_start, span_ids):
                    left_pass = True
                    left_kind = "open_delim"
            elif left_g.text in _REL_CHARS:
                if left_pos is not None and left_pos > 0:
                    flank_l = band_sorted[left_pos - 1]
                    if _is_math_atom_or_delim(flank_l, barriers) and (left_g.x0 - flank_l.x1) <= max(9.5, 0.95 * band_fs):
                        left_pass = True
                        left_kind = "relation"

        if not left_pass:
            continue

        # Right boundary operational check (Revised2 table)
        right_pass = False
        right_kind = ""
        if right_g is None:
            right_pass = True
            right_kind = "line_end"
        else:
            right_gap = right_g.x0 - rightmost_script.x1
            if right_g.explicit_space_before or right_gap >= word_gap_thresh:
                right_pass = True
                right_kind = "whitespace"
            elif right_g.text in _NON_BRIDGEABLE_PUNCT:
                right_pass = True
                right_kind = "punctuation"
            elif right_g.text in _CLOSE_DELIMS:
                l_scan_end = left_pos if left_pos is not None else -1
                if l_scan_end >= 0 and _has_matching_open_delim(right_g.text, band_sorted, l_scan_end, span_ids):
                    right_pass = True
                    right_kind = "close_delim"
            elif right_g.text in (",", "."):
                after_pos = right_pos + 1 if right_pos is not None else len(band_sorted)
                after_g = band_sorted[after_pos] if after_pos < len(band_sorted) else None
                if after_g is None:
                    right_pass = True
                    right_kind = f"trailing_{right_g.text}"
                else:
                    after_gap = after_g.x0 - right_g.x1
                    if after_g.explicit_space_before or after_gap >= word_gap_thresh or after_g.text in _SENTENCE_TRAIL_CLOSERS:
                        right_pass = True
                        right_kind = f"trailing_{right_g.text}"
            elif right_g.text in _REL_CHARS:
                if right_pos is not None and (right_pos + 1) < len(band_sorted):
                    flank_r = band_sorted[right_pos + 1]
                    if _is_math_atom_or_delim(flank_r, barriers) and (flank_r.x0 - right_g.x1) <= max(9.5, 0.95 * band_fs):
                        right_pass = True
                        right_kind = "relation"

        if not right_pass:
            continue

        # Isolated single-term line (both line_start and line_end) is ambiguous -> fail-closed
        if left_kind == "line_start" and right_kind == "line_end":
            continue

        # Guard C context checks against control false accepts:
        # 1. Single-letter English prose words ('a', 'A', 'I') with superscript digits -> footnote ambiguity
        if script_kind == "sup" and all_digits and base_g.text in _SINGLE_LETTER_PROSE_WORDS:
            if not (left_kind in ("open_delim", "relation") or right_kind in ("close_delim", "relation")):
                continue

        # 2. All-italic prose / epigraph / emphasis footnote guard
        if script_kind == "sup" and all_digits and left_kind not in ("open_delim", "relation") and right_kind not in ("close_delim", "relation"):
            prev_bw = _prev_barrier_word_before(
                band_sorted, idx, barriers, word_gap_thresh, band_fs, 4.0 * band_fs, base_g.x0
            )
            next_bw = _next_barrier_word_after(
                band_sorted, right_pos if right_pos is not None else len(band_sorted), barriers, word_gap_thresh, band_fs, 4.0 * band_fs, rightmost_script.x1
            )
            left_bw_italic = prev_bw is not None and all(has_font_name_italic_evidence(g.font_name) for g in prev_bw[1])
            right_bw_italic = next_bw is not None and all(has_font_name_italic_evidence(g.font_name) for g in next_bw[1])
            if (left_bw_italic and right_bw_italic) or (left_bw_italic and next_bw is None) or (right_bw_italic and prev_bw is None):
                continue

        # 3. Caption / figure / table label guard ('Figure A_1', 'Table S_1')
        prev_bw_cap = _prev_barrier_word_before(
            band_sorted, idx, barriers, word_gap_thresh, band_fs, 2.5 * band_fs, base_g.x0
        )
        if prev_bw_cap is not None and prev_bw_cap[0].lower() in _CAPTION_LABEL_WORDS:
            continue

        # 4. Italicized physical unit exponent guard ('10 m^2')
        if script_kind == "sup" and all_digits and base_g.text in _SINGLE_LETTER_UNIT_NAMES and left_pos is not None:
            if (base_g.x0 - left_g.x1) <= 1.5 * band_fs:
                prev_tok_str, _ = _collect_adjacent_word(band_sorted, left_pos, -1, word_gap_thresh, band_fs)
                if prev_tok_str and any(c.isdigit() for c in prev_tok_str) and all(c.isdigit() or c in ".," for c in prev_tok_str):
                    continue

        region_glyphs = [base_g] + script_glyphs
        bb = union_bboxes([g.bbox for g in region_glyphs])
        region_id = f"p{page_number}_c{column_index}_reg{seq:03d}"
        src_text = "".join(g.text for g in region_glyphs)
        dec = ExtractionDecision(
            decision_id=f"{region_id}_c1",
            candidate_type="publisher_italic_inline_seed",
            outcome=DecisionOutcome.ACCEPTED.value,
            source_glyph_ids=tuple(g.glyph_id for g in region_glyphs),
            source_bboxes=(bb,),
            evidence={
                "base_char": base_g.text,
                "base_font": base_g.font_name,
                "script_text": "".join(script_texts),
                "script_fonts": [g.font_name for g in script_glyphs],
                "script_kind": script_kind,
                "size_ratio": sg0_metrics["size_ratio"],
                "horiz_gap_ratio": sg0_metrics["horiz_gap_ratio"],
                "baseline_offset_ratio": sg0_metrics["baseline_offset_ratio"],
                "left_boundary": left_kind,
                "right_boundary": right_kind,
                "source_text": src_text,
            },
            confidence=0.90,
            constructed_node_type="ScriptNode",
            validation_status="c1_publisher_italic_seeded",
        )
        candidates.append(
            MathRegionCandidate(
                region_id=region_id,
                page_number=page_number,
                column_index=column_index,
                bbox=bb,
                glyphs=tuple(region_glyphs),
                vector_lines=(),
                source_text=src_text,
                is_inline=True,
                block_id=base_g.block_id,
                pre_decisions=(dec,),
                line_context_glyphs=select_line_context_fn(region_glyphs, band_sorted, band_fs),
            )
        )
        local_consumed.update(span_ids)
        seq += 1

    return (candidates, local_consumed)
