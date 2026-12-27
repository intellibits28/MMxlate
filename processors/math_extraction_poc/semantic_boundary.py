"""Stage 13 conservative semantic-boundary classification and physical-unit disambiguation.

All unit lexicons in this module are strictly supporting evidence only and never
act as standalone acceptance or stripping criteria. Ambiguous or unsupported
unit boundaries fail closed and preserve original source glyphs and bounding boxes.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import statistics
from typing import Any, Sequence

from processors.math_extraction_poc.models import DecisionOutcome, ExtractionDecision, GlyphBox, union_bboxes
from processors.math_ir import (
    BinaryOp,
    BinaryOpNode,
    DelimitedNode,
    FunctionAppNode,
    MathExpression,
    MathNode,
    NumberNode,
    RelationNode,
    ScriptNode,
    SymbolNode,
    SymbolStyle,
)


class SemanticTokenRole(str, Enum):
    """Conservative token-level roles at mathematical expression boundaries."""

    MATH_EXPRESSION = "math_expression"
    PHYSICAL_UNIT = "physical_unit"
    ORDINARY_PROSE = "ordinary_prose"
    MATH_PUNCTUATION = "math_punctuation"
    SENTENCE_PUNCTUATION = "sentence_punctuation"
    ADJACENT_EXPRESSION = "adjacent_expression"
    AMBIGUOUS = "ambiguous"


# Supporting unit lexicons (evidence only — never sufficient alone).
_SIMPLE_SINGLE_LETTER_UNITS = frozenset(
    {"m", "s", "g", "K", "V", "W", "A", "J", "N", "C", "F", "H", "L", "T", "\u03a9"}
)

_SIMPLE_MULTI_LETTER_UNITS = frozenset(
    {
        "cm", "mm", "km", "um", "\u03bcm", "nm", "pm", "fm",
        "mg", "kg", "ug", "\u03bcg",
        "ms", "us", "\u03bcs", "ns", "ps", "fs", "min", "hr",
        "Hz", "kHz", "MHz", "GHz", "THz",
        "eV", "keV", "MeV", "GeV", "TeV",
        "Pa", "kPa", "MPa", "GPa",
        "mV", "kV", "MV", "mW", "kW", "MW", "GW",
        "mA", "\u03bcA", "nA", "kJ", "MJ", "kN", "mN",
        "mol", "mmol", "mK", "uK", "\u03bcK",
        "rad", "mrad", "deg", "dB", "bar", "mbar", "atm",
        "ohm", "cal", "kcal", "Ah", "mAh", "Wh", "kWh",
        "px", "pt", "dpi",
    }
)

_COMPOUND_UNIT_NUMERATORS = frozenset({"m", "cm", "mm", "km", "kg", "g", "J", "N", "W", "V", "C", "rad", "deg", "mol"})
_COMPOUND_UNIT_DENOMINATORS = frozenset({"s", "h", "hr", "min", "m", "cm", "km", "K", "kg", "g", "mol", "L"})

_PROSE_WORDS_STOP_AND_ABBREV = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "where", "when", "which",
        "let", "set", "use", "using", "via", "into", "onto", "within", "without",
        "between", "after", "before", "above", "below", "near", "such", "than",
        "then", "also", "here", "thus", "hence", "viz", "are", "was", "were",
        "denotes", "represents", "approximately", "approx", "surpassing",
        "fig", "eq", "eqn", "tab", "sec", "ref", "refs", "al",
        "grams", "gram", "meters", "meter", "seconds", "second", "kelvin", "hertz",
        "google", "article",
    }
)

_KNOWN_MATH_OPERATOR_WORDS = frozenset(
    {
        "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan",
        "sinh", "cosh", "tanh", "coth", "log", "ln", "exp", "lim", "sup", "inf",
        "max", "min", "arg", "argmax", "argmin", "det", "dim", "ker", "deg", "gcd",
        "lcm", "diag", "tr", "rank", "mod", "sgn", "sign", "softmax", "sigmoid",
        "relu", "var", "cov", "grad", "div", "curl", "pr", "prob",
        "logistic", "uniform", "partial", "nabla", "infinity", "hbar", "ell",
        "dx", "dy", "dt", "dz", "du", "dv",
        "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta",
        "iota", "kappa", "lambda", "mu", "nu", "xi", "omicron", "pi", "rho",
        "sigma", "tau", "upsilon", "phi", "chi", "psi", "omega",
    }
)

_REL_CHARS = frozenset({"=", "\u2260", "\u2264", "\u2265", "<", ">", "\u2248", "\u2261", "\u2208", "\u2209", "\u2282", "\u2286", "\u2192", "\u21d2", "\u21d4"})
_OP_CHARS = frozenset({"+", "-", "\u2212", "*", "\u00b7", "\u2219", "/", "\u00d7", "\u2218", "\u2299", "\u2297", "\u2298", "\u222a", "\u2229", "\u223c"})
_SENTENCE_PUNCT = frozenset({".", ",", ";", ":"})
_OPEN_DELIMS = frozenset({"(", "[", "{"})
_CLOSE_DELIMS = frozenset({")", "]", "}"})
_LEADING_ANNOTATION_MARKER_CHARS = frozenset({"*", "\u2020", "\u2021", "\u00a7", "\u00b6"})


@dataclass(frozen=True)
class InlineBoundaryResult:
    """Result of right-boundary classification on an inline candidate run."""

    trimmed_indices: tuple[int, ...]
    expanded_indices: tuple[int, ...]
    role: str
    outcome: str  # "keep" | "exclude_external_unit" | "fail_closed"
    fail_outcome: str | None = None
    uncertainty_reason: str | None = None
    decisions: tuple[ExtractionDecision, ...] = ()


def _font_family_base(font_name: str) -> str:
    fn = font_name.strip()
    if "+" in fn:
        fn = fn.split("+", 1)[1]
    for sep in ("-", "."):
        if sep in fn:
            fn = fn.split(sep, 1)[0]
    return fn.lower()


def estimate_band_word_space(
    band_sorted: Sequence[GlyphBox],
    band_fs: float,
) -> float | None:
    """Estimate typical word spacing on one horizontal line using inter-word gaps."""
    if len(band_sorted) < 2 or band_fs <= 0.0:
        return None
    prose_gaps: list[float] = []
    all_word_gaps: list[float] = []
    lo_gap = 0.18 * band_fs
    hi_gap = 0.85 * band_fs
    base_tol = 0.35 * band_fs
    for i in range(1, len(band_sorted)):
        g_prev = band_sorted[i - 1]
        g_cur = band_sorted[i]
        if abs(g_cur.baseline_y - g_prev.baseline_y) > base_tol:
            continue
        gap = g_cur.x0 - g_prev.x1
        if lo_gap <= gap <= hi_gap:
            all_word_gaps.append(float(gap))
            if (not g_prev.is_math_font) and (not g_cur.is_math_font):
                prose_gaps.append(float(gap))
    if len(prose_gaps) >= 2:
        return float(statistics.median(prose_gaps))
    if all_word_gaps:
        return float(statistics.median(all_word_gaps))
    return None


def _delimiters_balanced(glyphs: Sequence[GlyphBox]) -> bool:
    stack: list[str] = []
    match_for = {")": "(", "]": "[", "}": "{"}
    for g in glyphs:
        t = g.text
        if t in _OPEN_DELIMS:
            stack.append(t)
        elif t in _CLOSE_DELIMS:
            if not stack or stack[-1] != match_for[t]:
                return False
            stack.pop()
    bar_cnt = sum(1 for g in glyphs if g.text == "|")
    dbar_cnt = sum(1 for g in glyphs if g.text == "\u2016")
    return (len(stack) == 0) and (bar_cnt % 2 == 0) and (dbar_cnt % 2 == 0)


def trim_boundary_punctuation(
    glyphs: Sequence[GlyphBox],
    body_sz: float,
    *,
    is_inline: bool,
) -> tuple[list[GlyphBox], list[GlyphBox]]:
    """Trim sentence punctuation outside balanced expressions while preserving decimals."""
    items = sorted(
        (g for g in glyphs if bool(g.text) and not g.text.isspace()),
        key=lambda g: (g.x0, g.cy),
    )
    if not items:
        return ([], [])

    trimmed: list[GlyphBox] = []

    # Trim leading stray sentence punctuation (e.g. `, x = 2`, `. x = 1`) while preserving `.5` decimals
    while items:
        first = items[0]
        if first.text in (",", ";", ":"):
            trimmed.append(items.pop(0))
            continue
        if first.text == "." and (len(items) < 2 or not items[1].text.isdigit()):
            trimmed.append(items.pop(0))
            continue
        break

    # Trim trailing stray sentence punctuation outside decimal numbers (only on horizontal tail)
    while items:
        last = items[-1]
        if last.text not in _SENTENCE_PUNCT:
            break
        # Check horizontal tail alignment with immediate predecessor so 2D matrices/fractions aren't clipped wrongly
        if len(items) >= 2:
            prev = items[-2]
            if last.text == "." and prev.text.isdigit() and is_inline:
                # Sentence-ending period after equation digits (`g_0 = 2.`) is sentence punctuation unless decimal follows
                pass
            if last.text == "," and len(items) >= 3:
                # Preserve internal interval commas `[a, b]` (closing bracket wasn't popped before comma)
                pass
        # Never strip comma/period if it sits inside a non-linear display block above/below another glyph at same x
        same_col_other = any(
            abs(o.cx - last.cx) <= 0.6 * body_sz and abs(o.baseline_y - last.baseline_y) > 0.65 * body_sz
            for o in items[:-1]
        )
        if same_col_other:
            break
        trimmed.append(items.pop())

    return (items, trimmed)


def _gather_token_cluster_right(
    start_idx: int,
    band_sorted: Sequence[GlyphBox],
    band_fs: float,
    max_lookahead: int = 8,
) -> tuple[list[int], str]:
    """Collect a tightly joined alphanumeric token (e.g. `Hz`, `cm`, `mK`, `GeV`) starting at start_idx."""
    if start_idx >= len(band_sorted):
        return ([], "")
    first = band_sorted[start_idx]
    if not (first.text.isalpha() or first.text == "\u00b0"):
        return ([], "")
    indices = [start_idx]
    word_gap = max(1.6, 0.20 * band_fs)
    i = start_idx + 1
    while i < len(band_sorted) and len(indices) < max_lookahead:
        prev = band_sorted[indices[-1]]
        cur = band_sorted[i]
        if abs(cur.baseline_y - prev.baseline_y) > 0.35 * band_fs:
            break
        gap = cur.x0 - prev.x1
        if gap > word_gap or gap < -1.5:
            break
        if cur.text.isalpha():
            indices.append(i)
            i += 1
        else:
            break
    txt = "".join(band_sorted[k].text for k in indices)
    return (indices, txt)


def _ends_with_numeric_literal(
    seq_indices: Sequence[int],
    band_sorted: Sequence[GlyphBox],
    band_fs: float,
) -> int | None:
    """Return start index of trailing numeric literal if seq ends with digits after relation/op/open-delim."""
    if not seq_indices:
        return None
    j = len(seq_indices) - 1
    last_g = band_sorted[seq_indices[j]]
    if not last_g.text.isdigit():
        return None
    while j >= 0:
        g = band_sorted[seq_indices[j]]
        if g.text.isdigit():
            j -= 1
        elif g.text == "." and j > 0 and j < len(seq_indices) - 1 and band_sorted[seq_indices[j - 1]].text.isdigit():
            j -= 1
        else:
            break
    num_start_pos = j + 1
    if num_start_pos == 0:
        return None
    prev_g = band_sorted[seq_indices[num_start_pos - 1]]
    if prev_g.text in _REL_CHARS or prev_g.text in _OP_CHARS or prev_g.text in _OPEN_DELIMS or prev_g.is_math_font:
        return seq_indices[num_start_pos]
    return None


def _looks_like_compound_unit_suffix(
    unit_end_band_idx: int,
    unit_text: str,
    band_sorted: Sequence[GlyphBox],
    band_fs: float,
) -> tuple[bool, list[int]]:
    """Detect compound unit continuation like `/s`, `/s^2`, `c^-1` immediately right of unit_text."""
    extra_idx: list[int] = []
    nxt = unit_end_band_idx + 1
    if nxt >= len(band_sorted):
        return (False, [])
    g_nxt = band_sorted[nxt]
    # Check `/s`, `/s^2`, `/h`, etc.
    if g_nxt.text == "/" and (g_nxt.x0 - band_sorted[unit_end_band_idx].x1) <= 0.45 * band_fs:
        denom_idxs, denom_txt = _gather_token_cluster_right(nxt + 1, band_sorted, band_fs)
        if unit_text in _COMPOUND_UNIT_NUMERATORS and denom_txt in _COMPOUND_UNIT_DENOMINATORS:
            extra_idx = [nxt, *denom_idxs]
            last_di = denom_idxs[-1]
            # Also include trailing exponent glyph like `2` in `m/s^2`
            if last_di + 1 < len(band_sorted):
                sup_g = band_sorted[last_di + 1]
                if (
                    sup_g.text in ("2", "3", "\u00b2", "\u00b3", "-")
                    and (sup_g.x0 - band_sorted[last_di].x1) <= 0.35 * band_fs
                    and (band_sorted[last_di].baseline_y - sup_g.baseline_y) >= 0.12 * band_fs
                ):
                    extra_idx.append(last_di + 1)
            return (True, extra_idx)
    # Check superscript unit exponent (`m^2`, `cm^-1`, `nm^2`)
    if g_nxt.text in ("\u00b2", "\u00b3", "\u207b", "2", "3", "-", "\u2212") and (
        g_nxt.x0 - band_sorted[unit_end_band_idx].x1 <= 0.35 * band_fs
        and (band_sorted[unit_end_band_idx].baseline_y - g_nxt.baseline_y) >= 0.12 * band_fs
    ):
        return (True, [nxt])
    return (False, [])


def analyze_inline_right_boundary(
    idx_run: Sequence[int],
    band_sorted: Sequence[GlyphBox],
    barriers: set[str],
    band_fs: float,
    line_word_space: float | None,
) -> InlineBoundaryResult:
    """Classify and resolve or fail closed on physical units at the right boundary of an inline run."""
    if len(idx_run) < 2:
        return InlineBoundaryResult(
            trimmed_indices=tuple(idx_run),
            expanded_indices=tuple(idx_run),
            role=SemanticTokenRole.MATH_EXPRESSION.value,
            outcome="keep",
        )

    prose_font_families = {
        _font_family_base(g.font_name)
        for g in band_sorted
        if g.glyph_id in barriers and (not g.is_math_font)
    }
    has_surrounding_prose = len([g for g in band_sorted if g.glyph_id in barriers]) >= 3
    last_band_i = idx_run[-1]
    last_g = band_sorted[last_band_i]

    # Case 0: Run already absorbed trailing degree unit (`25 °` or `25 °C`)
    if len(idx_run) >= 3 and (
        last_g.text == "\u00b0"
        or (last_g.text in ("C", "F") and band_sorted[idx_run[-2]].text == "\u00b0")
    ):
        ext = list(idx_run)
        if last_g.text == "\u00b0" and (last_band_i + 1) < len(band_sorted) and band_sorted[last_band_i + 1].text in ("C", "F"):
            ext.append(last_band_i + 1)
        deg_idxs = [k for k in ext[-2:] if band_sorted[k].text in ("\u00b0", "C", "F")]
        unit_str = "".join(band_sorted[k].text for k in deg_idxs)
        return InlineBoundaryResult(
            trimmed_indices=tuple(idx_run),
            expanded_indices=tuple(ext),
            role=SemanticTokenRole.AMBIGUOUS.value,
            outcome="fail_closed",
            fail_outcome=DecisionOutcome.UNSUPPORTED_STRUCTURE.value,
            uncertainty_reason="unit_boundary_ambiguity",
            decisions=(
                ExtractionDecision(
                    decision_id="sem_unit_deg_inrun",
                    candidate_type="semantic_boundary",
                    outcome=DecisionOutcome.UNSUPPORTED_STRUCTURE.value,
                    source_glyph_ids=tuple(band_sorted[k].glyph_id for k in deg_idxs),
                    source_bboxes=(union_bboxes([band_sorted[k].bbox for k in deg_idxs]),),
                    evidence={"unit_text": unit_str, "kind": "degree_unit"},
                    confidence=0.15,
                    rejected_alternatives=("MathExpression",),
                    validation_status="unit_boundary_ambiguity",
                    uncertainty_reason="unit_boundary_ambiguity",
                ),
            ),
        )

    # Case 1: Run ends in a numeric literal -> look ahead right of run for barriered multi-letter/compound/degree units
    num_start = _ends_with_numeric_literal(idx_run, band_sorted, band_fs)
    if num_start is not None:
        look_i = last_band_i + 1
        if look_i < len(band_sorted):
            lg = band_sorted[look_i]
            gap = lg.x0 - last_g.x1
            same_line = abs(lg.baseline_y - last_g.baseline_y) <= 0.45 * band_fs
            max_unit_gap = max(7.5, 0.85 * band_fs)
            if same_line and -1.5 <= gap <= max_unit_gap:
                # Degree unit (`25 °C`, `25 °F`)
                if lg.text == "\u00b0":
                    ext = [look_i]
                    if look_i + 1 < len(band_sorted) and band_sorted[look_i + 1].text in ("C", "F"):
                        ext.append(look_i + 1)
                    unit_str = "".join(band_sorted[k].text for k in ext)
                    return InlineBoundaryResult(
                        trimmed_indices=tuple(idx_run),
                        expanded_indices=tuple(list(idx_run) + ext),
                        role=SemanticTokenRole.AMBIGUOUS.value,
                        outcome="fail_closed",
                        fail_outcome=DecisionOutcome.UNSUPPORTED_STRUCTURE.value,
                        uncertainty_reason="unit_boundary_ambiguity",
                        decisions=(
                            ExtractionDecision(
                                decision_id="sem_unit_deg",
                                candidate_type="semantic_boundary",
                                outcome=DecisionOutcome.UNSUPPORTED_STRUCTURE.value,
                                source_glyph_ids=tuple(band_sorted[k].glyph_id for k in ext),
                                source_bboxes=(union_bboxes([band_sorted[k].bbox for k in ext]),),
                                evidence={"unit_text": unit_str, "gap_pt": round(gap, 3), "kind": "degree_unit"},
                                confidence=0.15,
                                rejected_alternatives=("MathExpression",),
                                validation_status="unit_boundary_ambiguity",
                                uncertainty_reason="unit_boundary_ambiguity",
                            ),
                        ),
                    )
                tok_idxs, tok_txt = _gather_token_cluster_right(look_i, band_sorted, band_fs)
                is_cmp, cmp_ext = (
                    _looks_like_compound_unit_suffix(tok_idxs[-1], tok_txt, band_sorted, band_fs)
                    if tok_idxs
                    else (False, [])
                )
                if tok_idxs and (
                    tok_txt in _SIMPLE_MULTI_LETTER_UNITS
                    or is_cmp
                    or (tok_txt in _SIMPLE_SINGLE_LETTER_UNITS and (look_i in idx_run or is_cmp))
                ):
                    all_unit_idxs = tok_idxs + cmp_ext
                    full_txt = "".join(band_sorted[k].text for k in all_unit_idxs)
                    return InlineBoundaryResult(
                        trimmed_indices=tuple(idx_run),
                        expanded_indices=tuple(list(idx_run) + all_unit_idxs),
                        role=SemanticTokenRole.AMBIGUOUS.value,
                        outcome="fail_closed",
                        fail_outcome=DecisionOutcome.AMBIGUOUS.value,
                        uncertainty_reason="unit_boundary_ambiguity",
                        decisions=(
                            ExtractionDecision(
                                decision_id="sem_unit_lookahead",
                                candidate_type="semantic_boundary",
                                outcome=DecisionOutcome.AMBIGUOUS.value,
                                source_glyph_ids=tuple(band_sorted[k].glyph_id for k in all_unit_idxs),
                                source_bboxes=(union_bboxes([band_sorted[k].bbox for k in all_unit_idxs]),),
                                evidence={
                                    "unit_text": full_txt,
                                    "gap_pt": round(gap, 3),
                                    "word_space_pt": round(line_word_space, 3) if line_word_space else None,
                                    "kind": "compound_or_multi_letter_unit",
                                },
                                confidence=0.20,
                                rejected_alternatives=("MathExpression",),
                                validation_status="unit_boundary_ambiguity",
                                uncertainty_reason="unit_boundary_ambiguity",
                            ),
                        ),
                    )

    # Case 2: Run currently ends with a single-letter (or multi-glyph) unit token immediately after a numeric literal
    if len(idx_run) >= 3 and last_g.text in _SIMPLE_SINGLE_LETTER_UNITS:
        prev_num_start = _ends_with_numeric_literal(idx_run[:-1], band_sorted, band_fs)
        if prev_num_start is not None:
            num_g = band_sorted[idx_run[-2]]
            gap = last_g.x0 - num_g.x1
            # Do not classify subscripted variables (`4 N_alpha`) or compound continuation (`m/s` handled) wrongly
            after_i = last_band_i + 1
            if after_i < len(band_sorted):
                ag = band_sorted[after_i]
                # Check if `last_g` has a right-attached subscript/superscript or compound `/s`
                if (
                    abs(ag.baseline_y - last_g.baseline_y) >= 0.12 * band_fs
                    and ag.font_size <= 0.85 * band_fs
                    and (ag.x0 - last_g.x1) <= 0.45 * band_fs
                ):
                    return InlineBoundaryResult(
                        trimmed_indices=tuple(idx_run),
                        expanded_indices=tuple(idx_run),
                        role=SemanticTokenRole.MATH_EXPRESSION.value,
                        outcome="keep",
                    )
                is_cmp, cmp_ext = _looks_like_compound_unit_suffix(last_band_i, last_g.text, band_sorted, band_fs)
                if is_cmp:
                    return InlineBoundaryResult(
                        trimmed_indices=tuple(idx_run),
                        expanded_indices=tuple(list(idx_run) + cmp_ext),
                        role=SemanticTokenRole.AMBIGUOUS.value,
                        outcome="fail_closed",
                        fail_outcome=DecisionOutcome.AMBIGUOUS.value,
                        uncertainty_reason="unit_boundary_ambiguity",
                        decisions=(
                            ExtractionDecision(
                                decision_id="sem_unit_compound",
                                candidate_type="semantic_boundary",
                                outcome=DecisionOutcome.AMBIGUOUS.value,
                                source_glyph_ids=tuple(
                                    band_sorted[k].glyph_id for k in [last_band_i, *cmp_ext]
                                ),
                                source_bboxes=(union_bboxes([band_sorted[k].bbox for k in [last_band_i, *cmp_ext]]),),
                                evidence={
                                    "unit_text": "".join(band_sorted[k].text for k in [last_band_i, *cmp_ext]),
                                    "gap_pt": round(gap, 3),
                                    "kind": "compound_unit",
                                },
                                confidence=0.20,
                                rejected_alternatives=("MathExpression",),
                                validation_status="unit_boundary_ambiguity",
                                uncertainty_reason="unit_boundary_ambiguity",
                            ),
                        ),
                    )

            core_glyphs = [band_sorted[k] for k in idx_run[:-1]]
            core_balanced = _delimiters_balanced(core_glyphs)
            core_has_math_font = any(cg.is_math_font for cg in core_glyphs)
            is_upright_non_math = (not last_g.is_italic) and (not last_g.is_math_font)
            matches_prose_font = (
                bool(prose_font_families) and _font_family_base(last_g.font_name) in prose_font_families
            )
            full_word_space = gap >= 0.30 * band_fs and (
                line_word_space is None or gap >= 0.80 * line_word_space
            )
            right_is_prose_or_punct = (
                after_i >= len(band_sorted)
                or band_sorted[after_i].glyph_id in barriers
                or band_sorted[after_i].text in _SENTENCE_PUNCT
                or band_sorted[after_i].text in _CLOSE_DELIMS
            )

            # Tight dedicated math-italic scalar factor (`E = mc^2`, `2m` with CMMI italic and tight kerning)
            if last_g.is_math_font and last_g.is_italic and gap <= 0.20 * band_fs and not is_upright_non_math:
                return InlineBoundaryResult(
                    trimmed_indices=tuple(idx_run),
                    expanded_indices=tuple(idx_run),
                    role=SemanticTokenRole.MATH_EXPRESSION.value,
                    outcome="keep",
                )

            # Strict multi-signal EXTERNAL_PROSE_UNIT exclusion
            if (
                has_surrounding_prose
                and core_balanced
                and core_has_math_font
                and is_upright_non_math
                and matches_prose_font
                and full_word_space
                and right_is_prose_or_punct
            ):
                return InlineBoundaryResult(
                    trimmed_indices=tuple(idx_run[:-1]),
                    expanded_indices=tuple(idx_run),
                    role=SemanticTokenRole.PHYSICAL_UNIT.value,
                    outcome="exclude_external_unit",
                    decisions=(
                        ExtractionDecision(
                            decision_id="sem_ext_unit",
                            candidate_type="semantic_boundary",
                            outcome=DecisionOutcome.ACCEPTED.value,
                            source_glyph_ids=(last_g.glyph_id,),
                            source_bboxes=(last_g.bbox,),
                            evidence={
                                "excluded_unit": last_g.text,
                                "unit_font": last_g.font_name,
                                "gap_pt": round(gap, 3),
                                "line_word_space_pt": round(line_word_space, 3) if line_word_space else None,
                                "core_balanced": True,
                                "core_has_math_font": True,
                                "matches_prose_font_family": True,
                            },
                            confidence=0.92,
                            constructed_node_type="InlineMathRegion",
                            validation_status="excluded_external_prose_unit",
                        ),
                    ),
                )

            # Otherwise ambiguous trailing unit vs variable role -> fail closed, keep unit in preserved bbox
            reason = (
                "unit_boundary_ambiguity"
                if (is_upright_non_math or not core_balanced)
                else "unresolved_symbol_role"
            )
            return InlineBoundaryResult(
                trimmed_indices=tuple(idx_run),
                expanded_indices=tuple(idx_run),
                role=SemanticTokenRole.AMBIGUOUS.value,
                outcome="fail_closed",
                fail_outcome=DecisionOutcome.AMBIGUOUS.value,
                uncertainty_reason=reason,
                decisions=(
                    ExtractionDecision(
                        decision_id="sem_unit_ambig",
                        candidate_type="semantic_boundary",
                        outcome=DecisionOutcome.AMBIGUOUS.value,
                        source_glyph_ids=(last_g.glyph_id,),
                        source_bboxes=(last_g.bbox,),
                        evidence={
                            "symbol_text": last_g.text,
                            "unit_font": last_g.font_name,
                            "is_italic": last_g.is_italic,
                            "gap_pt": round(gap, 3),
                            "line_word_space_pt": round(line_word_space, 3) if line_word_space else None,
                            "core_balanced": core_balanced,
                            "core_has_math_font": core_has_math_font,
                        },
                        confidence=0.20,
                        rejected_alternatives=("MathExpression",),
                        validation_status=reason,
                        uncertainty_reason=reason,
                    ),
                ),
            )

    return InlineBoundaryResult(
        trimmed_indices=tuple(idx_run),
        expanded_indices=tuple(idx_run),
        role=SemanticTokenRole.MATH_EXPRESSION.value,
        outcome="keep",
    )


def split_adjacent_same_line_expressions(
    glyphs: Sequence[GlyphBox],
    body_sz: float,
    *,
    line_word_space: float | None = None,
) -> tuple[list[list[GlyphBox]], ExtractionDecision | None]:
    """Conservatively split wide-gap adjacent single-line equations or fail closed."""
    ordered = sorted(
        (g for g in glyphs if bool(g.text) and not g.text.isspace()),
        key=lambda g: (g.x0, g.cy),
    )
    if len(ordered) < 5:
        return ([ordered] if ordered else [], None)

    # Only operate on single-line baselines (vertical envelope compact)
    base_y = float(statistics.median(g.baseline_y for g in ordered))
    if any(abs(g.baseline_y - base_y) > 0.90 * body_sz for g in ordered):
        return ([ordered], None)

    # Identify top-level relation indices (outside delimiters)
    depth = 0
    rel_indices: list[int] = []
    for idx, g in enumerate(ordered):
        if g.text in _OPEN_DELIMS:
            depth += 1
        elif g.text in _CLOSE_DELIMS and depth > 0:
            depth -= 1
        elif depth == 0 and g.text in _REL_CHARS:
            rel_indices.append(idx)

    if len(rel_indices) < 2:
        return ([ordered], None)

    r1, r2 = rel_indices[0], rel_indices[1]
    between = ordered[r1 + 1 : r2]
    if not between:
        return ([ordered], None)

    # Preserve chained inequalities like `0 < x < 1` or `0.5 < p_T < 5.0` where middle has no wide internal split gap
    mid_max_gap = max(
        (between[k].x0 - between[k - 1].x1 for k in range(1, len(between))),
        default=0.0,
    )
    if len(between) <= 3 and mid_max_gap < max(0.35 * body_sz, line_word_space or 0.35 * body_sz):
        # Single variable/number token between two relations -> chained inequality, not two adjacent equations
        has_op_between = any(g.text in _OP_CHARS or g.text in _SENTENCE_PUNCT for g in between)
        if not has_op_between:
            return ([ordered], None)

    # Find widest valid split boundary strictly between r1 + 1 and r2 at delimiter depth == 0
    split_pos = -1
    best_gap = -1.0
    depth = 0
    for idx in range(len(ordered) - 1):
        g_l = ordered[idx]
        if g_l.text in _OPEN_DELIMS:
            depth += 1
        elif g_l.text in _CLOSE_DELIMS and depth > 0:
            depth -= 1
        if idx <= r1 or idx >= r2:
            continue
        if depth != 0:
            continue
        g_r = ordered[idx + 1]
        if g_l.text in _OP_CHARS or g_l.text in _REL_CHARS or g_r.text in _OP_CHARS or g_r.text in _REL_CHARS:
            continue
        gap = g_r.x0 - g_l.x1
        if gap > best_gap:
            best_gap = gap
            split_pos = idx + 1

    split_thresh = max(1.15 * body_sz, 2.2 * (line_word_space or 0.38 * body_sz))
    if split_pos > 0 and best_gap >= split_thresh:
        left_part = ordered[:split_pos]
        right_part = ordered[split_pos:]
        if _delimiters_balanced(left_part) and _delimiters_balanced(right_part):
            right_splits, right_dec = split_adjacent_same_line_expressions(
                right_part, body_sz, line_word_space=line_word_space
            )
            if right_dec is not None:
                return ([ordered], right_dec)
            return ([left_part, *right_splits], None)

    fail_dec = ExtractionDecision(
        decision_id="sem_adj_expr",
        candidate_type="semantic_boundary",
        outcome=DecisionOutcome.AMBIGUOUS.value,
        source_glyph_ids=tuple(g.glyph_id for g in ordered),
        source_bboxes=(union_bboxes([g.bbox for g in ordered]),),
        evidence={
            "relation_count": len(rel_indices),
            "best_split_gap_pt": round(float(best_gap), 3),
            "split_threshold_pt": round(float(split_thresh), 3),
        },
        confidence=0.18,
        rejected_alternatives=("MathExpression",),
        validation_status="adjacent_expression_contamination",
        uncertainty_reason="adjacent_expression_contamination",
    )
    return ([ordered], fail_dec)


def _walk_implicit_mul_chains(node: MathNode, out_chains: list[list[MathNode]]) -> None:
    """Collect maximal flattened leaf sequences under BinaryOpNode(IMPLICIT_MUL) nodes."""
    if isinstance(node, BinaryOpNode) and node.op == BinaryOp.IMPLICIT_MUL.value:
        stack: list[MathNode] = [node]
        leaves: list[MathNode] = []
        while stack:
            cur = stack.pop()
            if isinstance(cur, BinaryOpNode) and cur.op == BinaryOp.IMPLICIT_MUL.value:
                stack.append(cur.right)
                stack.append(cur.left)
            else:
                leaves.append(cur)
        out_chains.append(leaves)
        for lf in leaves:
            if not isinstance(lf, (SymbolNode, NumberNode)):
                _walk_implicit_mul_chains(lf, out_chains)
        return

    for attr in ("left", "right", "body", "base", "subscript", "superscript", "operand", "callee", "numerator", "denominator", "content", "lhs", "rhs", "lower", "upper"):
        if hasattr(node, attr):
            val = getattr(node, attr)
            if val is not None:
                _walk_implicit_mul_chains(val, out_chains)
    for seq_attr in ("args", "rows", "cells", "lines"):
        if hasattr(node, seq_attr):
            for item in getattr(node, seq_attr):
                _walk_implicit_mul_chains(item, out_chains)


def _find_stray_punctuation_symbol(node: MathNode) -> str | None:
    if isinstance(node, SymbolNode) and node.name in (".", ",", ";", ":", "?", "!"):
        return node.name
    for attr in ("left", "right", "body", "base", "subscript", "superscript", "operand", "callee", "numerator", "denominator", "content", "lhs", "rhs", "lower", "upper"):
        if hasattr(node, attr):
            val = getattr(node, attr)
            if val is not None:
                hit = _find_stray_punctuation_symbol(val)
                if hit is not None:
                    return hit
    for seq_attr in ("args", "rows", "cells", "lines"):
        if hasattr(node, seq_attr):
            for item in getattr(node, seq_attr):
                hit = _find_stray_punctuation_symbol(item)
                if hit is not None:
                    return hit
    return None


def _has_wide_gap_in_glyphs(glyphs: Sequence[GlyphBox], body_sz: float, word_space: float | None) -> float | None:
    if len(glyphs) < 2:
        return None
    gs = sorted(glyphs, key=lambda g: g.x0)
    thresh = max(1.35 * body_sz, 2.5 * (word_space or 0.38 * body_sz))
    for i in range(1, len(gs)):
        if abs(gs[i].baseline_y - gs[i - 1].baseline_y) <= 0.45 * body_sz:
            gap = gs[i].x0 - gs[i - 1].x1
            if gap >= thresh:
                return float(gap)
    return None


def evaluate_semantic_boundary_post_gate(
    region: Any,
    expr: MathExpression,
    typst_output: str,
    body_sz: float,
) -> tuple[bool, str | None, str | None, dict[str, Any] | None]:
    """Post-AST semantic boundary audit. Returns (passed, outcome, reason, evidence)."""
    # 1. Punctuation boundary contamination (`b italic(".")`, `s italic(":") t italic(":")`, `x = 5,`)
    punct = _find_stray_punctuation_symbol(expr.root)
    if punct is not None:
        return (
            False,
            DecisionOutcome.AMBIGUOUS.value,
            "punctuation_boundary_contamination",
            {"punctuation_symbol": punct, "typst_output": typst_output[:80]},
        )

    glyphs = list(region.glyphs)
    glyph_by_bbox = {
        (round(g.bbox[0], 3), round(g.bbox[1], 3), round(g.bbox[2], 3), round(g.bbox[3], 3)): g
        for g in glyphs
    }
    word_space = estimate_band_word_space(sorted(glyphs, key=lambda g: g.x0), body_sz)

    # 2. Inline prose words & multi-letter / ambiguous unit chains across all nested IMPLICIT_MUL nodes
    chains: list[list[MathNode]] = []
    _walk_implicit_mul_chains(expr.root, chains)
    # Also inspect FunctionAppNode.callee chains (like `Google(2020)`)
    def _walk_funcs(n: MathNode) -> None:
        if isinstance(n, FunctionAppNode) and isinstance(n.callee, SymbolNode):
            chains.append([n.callee])
        for attr in ("left", "right", "body", "operand", "numerator", "denominator", "content", "lhs", "rhs"):
            if hasattr(n, attr) and getattr(n, attr) is not None:
                _walk_funcs(getattr(n, attr))
    _walk_funcs(expr.root)

    for ch in chains:
        # 2a. Contiguous non-math-font alpha runs forming ordinary English words (`Google`, `grams`, `ARTICLE`, `Eq`)
        alpha_run: list[SymbolNode] = []
        def _flush_alpha_run() -> tuple[bool, str | None, str | None, dict[str, Any] | None] | None:
            if not alpha_run:
                return None
            word = "".join(s.name for s in alpha_run)
            low = word.lower()
            is_all_non_math_font = all(
                (
                    s.provenance is not None
                    and tuple(s.provenance.bbox) in glyph_by_bbox
                    and (not glyph_by_bbox[tuple(s.provenance.bbox)].is_math_font)
                )
                or s.style == SymbolStyle.UPRIGHT.value
                for s in alpha_run
            )
            if low in _PROSE_WORDS_STOP_AND_ABBREV and is_all_non_math_font:
                return (
                    False,
                    DecisionOutcome.REJECTED.value,
                    "inline_prose_contamination",
                    {"prose_word": word, "typst_output": typst_output[:80]},
                )
            if len(word) >= 4 and low.isalpha() and low not in _KNOWN_MATH_OPERATOR_WORDS and is_all_non_math_font:
                return (
                    False,
                    DecisionOutcome.REJECTED.value,
                    "inline_prose_contamination",
                    {"prose_word": word, "typst_output": typst_output[:80]},
                )
            return None

        for leaf in ch:
            if isinstance(leaf, SymbolNode) and len(leaf.name) == 1 and leaf.name.isascii() and leaf.name.isalpha():
                alpha_run.append(leaf)
            else:
                res = _flush_alpha_run()
                if res is not None:
                    return res
                alpha_run = []
                if isinstance(leaf, SymbolNode):
                    low = leaf.name.lower()
                    if low in _PROSE_WORDS_STOP_AND_ABBREV or (
                        len(leaf.name) >= 4 and leaf.name.isalpha() and low not in _KNOWN_MATH_OPERATOR_WORDS and leaf.style == SymbolStyle.UPRIGHT.value
                    ):
                        return (
                            False,
                            DecisionOutcome.REJECTED.value,
                            "inline_prose_contamination",
                            {"prose_word": leaf.name, "typst_output": typst_output[:80]},
                        )
        res = _flush_alpha_run()
        if res is not None:
            return res

        # 2b. NumberNode followed by physical-unit candidate in IMPLICIT_MUL
        for idx, leaf in enumerate(ch):
            if not isinstance(leaf, NumberNode):
                continue
            rem = ch[idx + 1 :]
            if not rem:
                continue
            # Collect contiguous unit letters right after the number
            unit_syms: list[SymbolNode] = []
            for rnode in rem:
                if isinstance(rnode, SymbolNode) and len(rnode.name) == 1 and rnode.name.isascii() and rnode.name.isalpha():
                    unit_syms.append(rnode)
                else:
                    break
            unit_str = "".join(s.name for s in unit_syms)
            if len(unit_syms) >= 2 and unit_str in _SIMPLE_MULTI_LETTER_UNITS:
                return (
                    False,
                    DecisionOutcome.AMBIGUOUS.value,
                    "unit_boundary_ambiguity",
                    {"number": leaf.value, "unit": unit_str, "typst_output": typst_output[:80]},
                )
            if len(unit_syms) == 1 and len(rem) == 1:
                u_sym = unit_syms[0]
                if u_sym.name in _SIMPLE_SINGLE_LETTER_UNITS:
                    g_u = glyph_by_bbox.get(tuple(u_sym.provenance.bbox)) if u_sym.provenance else None
                    g_n = glyph_by_bbox.get(tuple(leaf.provenance.bbox)) if leaf.provenance else None
                    gap = (g_u.x0 - g_n.x1) if (g_u is not None and g_n is not None) else 0.0
                    is_upright_or_non_math = (u_sym.style == SymbolStyle.UPRIGHT.value) or (
                        g_u is not None and (not g_u.is_math_font)
                    )
                    if is_upright_or_non_math:
                        return (
                            False,
                            DecisionOutcome.AMBIGUOUS.value,
                            "unit_boundary_ambiguity",
                            {"number": leaf.value, "unit": u_sym.name, "gap_pt": round(gap, 3)},
                        )
                    if gap >= 0.25 * body_sz:
                        return (
                            False,
                            DecisionOutcome.AMBIGUOUS.value,
                            "unresolved_symbol_role",
                            {"number": leaf.value, "symbol": u_sym.name, "gap_pt": round(gap, 3)},
                        )

    # 3. Compound unit in BinaryOpNode(DIV) like `(20 * m) / s` or `9.81 * m / s^2`
    def _find_compound_unit_div(n: MathNode) -> tuple[str, str] | None:
        if isinstance(n, BinaryOpNode) and n.op == BinaryOp.DIV.value:
            num_unit: str | None = None
            den_unit: str | None = None
            if isinstance(n.left, BinaryOpNode) and n.left.op == BinaryOp.IMPLICIT_MUL.value:
                if isinstance(n.left.left, NumberNode) and isinstance(n.left.right, SymbolNode):
                    if n.left.right.name in _COMPOUND_UNIT_NUMERATORS:
                        num_unit = n.left.right.name
            if isinstance(n.right, SymbolNode) and n.right.name in _COMPOUND_UNIT_DENOMINATORS:
                den_unit = n.right.name
            elif isinstance(n.right, ScriptNode) and isinstance(n.right.base, SymbolNode) and n.right.base.name in _COMPOUND_UNIT_DENOMINATORS:
                den_unit = n.right.base.name
            if num_unit and den_unit:
                return (num_unit, den_unit)
        for attr in ("left", "right", "body", "lhs", "rhs", "content"):
            if hasattr(n, attr) and getattr(n, attr) is not None:
                hit = _find_compound_unit_div(getattr(n, attr))
                if hit is not None:
                    return hit
        return None

    cmp_hit = _find_compound_unit_div(expr.root)
    if cmp_hit is not None:
        return (
            False,
            DecisionOutcome.AMBIGUOUS.value,
            "unit_boundary_ambiguity",
            {"compound_unit": f"{cmp_hit[0]}/{cmp_hit[1]}", "typst_output": typst_output[:80]},
        )

    # 4. Wide baseline gap inside single-line linear expression indicating unsplit adjacent expressions
    if len(glyphs) >= 4:
        base_y = float(statistics.median(g.baseline_y for g in glyphs))
        if all(abs(g.baseline_y - base_y) <= 0.65 * body_sz for g in glyphs):
            wide_gap = _has_wide_gap_in_glyphs(glyphs, body_sz, word_space)
            if wide_gap is not None and isinstance(expr.root, (RelationNode, BinaryOpNode)):
                return (
                    False,
                    DecisionOutcome.AMBIGUOUS.value,
                    "adjacent_expression_contamination",
                    {"wide_gap_pt": round(wide_gap, 3), "typst_output": typst_output[:80]},
                )

    return (True, None, None, None)


def analyze_leading_annotation_marker(
    region_glyphs: Sequence[GlyphBox],
    band_glyphs: Sequence[GlyphBox],
    band_fs: float,
    barriers: set[str] | frozenset[str],
    *,
    word_space: float | None = None,
    decision_prefix: str = "lead_marker",
) -> tuple[list[GlyphBox], ExtractionDecision | None, str]:
    """Distinguish leading footnote/annotation markers (`*`, `†`, `‡`, `§`, `¶`) from binary operators.

    Does not inspect U+2217 (`∗`) or U+22C6 (`⋆`). Only inspects the leftmost glyph of a
    candidate region when the next glyph is an operand (alphanumeric or math-font symbol).
    """
    sorted_reg = sorted(
        (g for g in region_glyphs if bool(g.text) and not g.text.isspace()),
        key=lambda g: (g.x0, g.cy),
    )
    if len(sorted_reg) < 2:
        return (sorted_reg, None, "keep")

    marker = sorted_reg[0]
    if marker.text not in _LEADING_ANNOTATION_MARKER_CHARS:
        return (sorted_reg, None, "keep")

    nxt = sorted_reg[1]
    nxt_is_punct_or_op = all(
        ch in _REL_CHARS or ch in _OP_CHARS or ch in _SENTENCE_PUNCT or ch in _CLOSE_DELIMS
        for ch in nxt.text
    )
    if nxt_is_punct_or_op or not (nxt.text.isalnum() or nxt.is_math_font):
        return (sorted_reg, None, "keep")

    left_candidates = [
        g
        for g in band_glyphs
        if g.glyph_id != marker.glyph_id
        and g.x0 < marker.x0
        and bool(g.text)
        and not g.text.isspace()
        and abs(g.baseline_y - marker.baseline_y) <= max(2.5, 0.45 * band_fs)
    ]
    left_g = max(left_candidates, key=lambda g: g.x1) if left_candidates else None
    left_gap = round(marker.x0 - left_g.x1, 3) if left_g is not None else None
    baseline_delta = round(marker.baseline_y - left_g.baseline_y, 3) if left_g is not None else None

    has_left_operand = False
    if left_g is not None and not marker.explicit_space_before:
        same_base = abs(left_g.baseline_y - marker.baseline_y) <= max(2.0, 0.25 * band_fs)
        is_atom_or_close = (
            left_g.glyph_id not in barriers
            and (left_g.text.isalnum() or left_g.is_math_font or left_g.text in _CLOSE_DELIMS)
        )
        max_op_gap = max(float(word_space or 0.0), 1.4)
        if same_base and is_atom_or_close and -2.0 <= (marker.x0 - left_g.x1) <= max_op_gap:
            has_left_operand = True

    if has_left_operand:
        return (sorted_reg, None, "keep")

    evidence = {
        "marker_text": marker.text,
        "marker_font": marker.font_name,
        "marker_flags": marker.font_flags,
        "marker_is_math_font": bool(marker.is_math_font),
        "explicit_space_before": bool(marker.explicit_space_before),
        "left_neighbor_text": left_g.text if left_g is not None else None,
        "left_neighbor_is_barrier": bool(left_g is not None and left_g.glyph_id in barriers),
        "left_gap_pt": left_gap,
        "baseline_delta_pt": baseline_delta,
    }
    if marker.is_math_font:
        dec = ExtractionDecision(
            decision_id=decision_prefix,
            candidate_type="semantic_boundary",
            outcome=DecisionOutcome.AMBIGUOUS.value,
            source_glyph_ids=tuple(g.glyph_id for g in sorted_reg),
            source_bboxes=(union_bboxes([g.bbox for g in sorted_reg]),),
            evidence=evidence,
            confidence=0.20,
            rejected_alternatives=("InlineMathRegion",),
            validation_status="leading_marker_role_ambiguous",
            uncertainty_reason="leading_marker_role_ambiguous",
        )
        return (sorted_reg, dec, "ambiguous")

    kept = sorted_reg[1:]
    dec = ExtractionDecision(
        decision_id=decision_prefix,
        candidate_type="semantic_boundary",
        outcome=DecisionOutcome.ACCEPTED.value,
        source_glyph_ids=(marker.glyph_id,),
        source_bboxes=(marker.bbox,),
        evidence=evidence,
        confidence=0.92,
        constructed_node_type="ExcludedLeadingAnnotationMarker",
        validation_status="excluded_leading_annotation_marker",
    )
    return (kept, dec, "exclude_leading_marker")


__all__ = [
    "InlineBoundaryResult",
    "SemanticTokenRole",
    "analyze_inline_right_boundary",
    "analyze_leading_annotation_marker",
    "estimate_band_word_space",
    "evaluate_semantic_boundary_post_gate",
    "split_adjacent_same_line_expressions",
    "trim_boundary_punctuation",
]
