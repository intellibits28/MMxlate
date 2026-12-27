"""Fail-closed pre-AST and post-AST reliability gates for Stage 10 Math Extraction PoC."""

from __future__ import annotations

import statistics
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Sequence

from processors.math_extraction_poc.font_registry import (
    is_unsupported_symbol_font,
    lookup_verified_glyph_mapping,
)
from processors.math_extraction_poc.models import DecisionOutcome, GlyphBox, MathRegionCandidate
from processors.math_extraction_poc.semantic_boundary import evaluate_semantic_boundary_post_gate
from processors.math_ir import (
    AlignedEquationsNode,
    BinaryOpNode,
    DelimitedNode,
    EquationLineNode,
    FractionNode,
    FunctionAppNode,
    IntervalNode,
    MathExpression,
    MathNode,
    MatrixCellNode,
    MatrixNode,
    MatrixRowNode,
    NumberNode,
    RelationNode,
    ScriptNode,
    SymbolNode,
    UnaryOpNode,
)

try:
    from processors.math_extraction_poc.unicode_scripts import (
        is_supported_unicode_script_char,
        is_unmapped_unicode_compat_char,
    )
except ImportError:  # Before Phase 3 module creation or if intentionally isolated
    def is_supported_unicode_script_char(ch: str) -> bool:  # type: ignore[misc]
        return False

    def is_unmapped_unicode_compat_char(ch: str) -> bool:  # type: ignore[misc]
        return False


MAX_REGION_GLYPHS = 250

_ALLOWED_ASCII_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+-*/=()[]{}.,:|<>^"
)

_SUPPORTED_REL_AND_OP_UNICODE = frozenset(
    {
        "\u2212",  # − minus
        "\u00b7",  # · cdot
        "\u2219",  # ∙ bullet op
        "\u00d7",  # × times
        "\u2218",  # ∘ compose
        "\u2299",  # ⊙ hadamard
        "\u2297",  # ⊗ kronecker
        "\u2298",  # ⊘ hadamard div
        "\u222a",  # ∪ union
        "\u2229",  # ∩ intersect
        "\u2260",  # ≠
        "\u2264",  # ≤
        "\u2265",  # ≥
        "\u2248",  # ≈
        "\u2261",  # ≡
        "\u2208",  # ∈
        "\u2209",  # ∉
        "\u2282",  # ⊂
        "\u2286",  # ⊆
        "\u2192",  # →
        "\u21d2",  # ⇒
        "\u21d4",  # ⇔
        "\u2016",  # ‖ double vertical line
        "\u2202",  # ∂
        "\u2207",  # ∇
        "\u221e",  # ∞
        "\u210e",  # ℎ
        "\u210b",  # ℋ
        "\u2110",  # ℐ
        "\u2112",  # ℒ
        "\u2113",  # ℓ
        "\u211b",  # ℛ
        "\u212c",  # ℬ
        "\u2130",  # ℰ
        "\u2131",  # ℱ
        "\u2133",  # ℳ
        "\u2102",  # ℂ
        "\u210d",  # ℍ
        "\u2115",  # ℕ
        "\u2119",  # ℙ
        "\u211a",  # ℚ
        "\u211d",  # ℝ
        "\u2124",  # ℤ
        "\u210f",  # ℏ
    }
)

_SUPPORTED_GREEK_CHARS = frozenset(
    {chr(cp) for cp in range(0x03B1, 0x03CA)}
    | {
        "\u03f5",  # ϵ
        "\u03d5",  # ϕ
        "\u03d1",  # ϑ
        "\u03f0",  # ϰ
        "\u03f1",  # ϱ
        "\u03d6",  # ϖ
        "\u0393",  # Γ
        "\u0394",  # Δ
        "\u0398",  # Θ
        "\u039b",  # Λ
        "\u039e",  # Ξ
        "\u03a0",  # Π
        "\u03a3",  # Σ (allowed only when NOT used as big operator)
        "\u03a5",  # Υ
        "\u03a6",  # Φ
        "\u03a8",  # Ψ
        "\u03a9",  # Ω
    }
)

_PUBLISHER_MOJIBAKE_CHARS = frozenset(
    {
        "\u00bc", "\u00bd", "\u00be", "\u00f0", "\u00de", "\u00fe",
        "\u00a4", "\u00b6", "\ufffd", "\u00df", "\u00f8", "\u00d8",
        "\ufb00", "\ufb01", "\ufb02", "\ufb03", "\ufb04", "\ufb05", "\ufb06",
    }
)

_UNSUPPORTED_MATH_CONSTRUCT_CHARS = frozenset(
    {
        "\u221a",  # √
        "\u2211",  # ∑
        "\u220f",  # ∏
        "\u222b",  # ∫
        "\u222c",  # ∬
        "\u222d",  # ∭
        "\u222e",  # ∮
        "\u221d",  # ∝
        "\u223c",  # ∼
        "\u2243",  # ≃
        "\u2245",  # ≅
        "\u00b1",  # ±
        "\u2213",  # ∓
        "\u2190",  # ←
        "\u2194",  # ↔
        "\u21a6",  # ↦
        "\u2200",  # ∀
        "\u2203",  # ∃
        "\u00ac",  # ¬
        "\u2227",  # ∧
        "\u2228",  # ∨
        "\u2026",  # …
        "\u22ef",  # ⋯
        "\u22ee",  # ⋮
        "\u22f1",  # ⋱
        "\u00b0",  # °
        "\u2032",  # ′
        "\u2033",  # ″
        "\u25cb",  # ○
        "\u25a1",  # □
        "\u25b3",  # △
        "\u20dd",  # ⃝ combining enclosing circle
    }
)

_KNOWN_MATH_WORDS = frozenset(
    {
        "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan",
        "sinh", "cosh", "tanh", "coth", "log", "ln", "exp", "lim", "sup", "inf",
        "max", "min", "arg", "argmax", "argmin", "det", "dim", "ker", "deg", "gcd",
        "lcm", "diag", "tr", "rank", "mod", "sgn", "sign", "softmax", "sigmoid",
        "relu", "var", "cov", "grad", "div", "curl", "partial", "nabla", "infinity",
        "hbar", "ell", "dx", "dy", "dt", "dz", "du", "dv", "logistic", "alpha", "beta", "gamma",
        "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu",
        "nu", "xi", "omicron", "pi", "rho", "sigma", "tau", "upsilon", "phi", "chi",
        "psi", "omega",
    }
)

_ENGLISH_STOPWORDS = frozenset(
    {
        "the", "and", "with", "that", "from", "this", "where", "when", "which",
        "have", "into", "using", "each", "then", "such", "also", "only", "for",
        "are", "was", "were", "been", "will", "would", "can", "may", "must",
        "given", "because", "therefore", "means", "practice", "version", "rather",
        "constrained", "than", "full", "dependent", "both", "more", "most",
        "other", "some", "these", "those", "here", "there", "about", "after",
        "before", "between", "under", "over", "through", "such", "into",
    }
)


@dataclass(frozen=True)
class GateCheckResult:
    """Result of pre-AST or post-AST fail-closed validation."""

    passed: bool
    outcome: str | None = None
    reason: str | None = None
    candidate_type: str = "gate"
    evidence: dict[str, Any] = field(default_factory=dict)


def _is_math_alphanum_char(ch: str) -> bool:
    cp = ord(ch)
    return 0x1D400 <= cp <= 0x1D7FF


def _is_unicode_compat_script_codepoint(ch: str) -> bool:
    cp = ord(ch)
    return (
        cp in (0x00B2, 0x00B3, 0x00B9, 0x2071, 0x207F, 0x2C7C)
        or (0x2070 <= cp <= 0x209F)
        or (0x1D2C <= cp <= 0x1D6A)
        or (0x1D9C <= cp <= 0x1DBF)
    )


def _has_combining_or_precomposed_accent(ch: str) -> bool:
    cat = unicodedata.category(ch)
    if cat in ("Mn", "Mc", "Me"):
        return True
    if ch.isalpha() and ord(ch) > 127 and ch not in _SUPPORTED_GREEK_CHARS and not _is_math_alphanum_char(ch):
        decomp = unicodedata.decomposition(ch)
        if decomp and "<" not in decomp:
            return True
    return False


def _has_ellipsis_sequence(glyphs: Sequence[GlyphBox], source_text: str) -> bool:
    if "..." in (source_text or "") or "\u2026" in (source_text or ""):
        return True
    ordered = sorted(glyphs, key=lambda g: (round(g.baseline_y / 4.0), g.x0))
    dot_run = 0
    prev_x1: float | None = None
    prev_y: float | None = None
    for g in ordered:
        if g.text == ".":
            if (
                prev_x1 is not None
                and prev_y is not None
                and abs(g.baseline_y - prev_y) <= max(3.5, 0.35 * g.font_size)
                and (g.x0 - prev_x1) <= max(6.0, 0.75 * g.font_size)
            ):
                dot_run += 1
            else:
                dot_run = 1
            prev_x1 = g.x1
            prev_y = g.baseline_y
            if dot_run >= 3:
                return True
        else:
            dot_run = 0
            prev_x1 = None
            prev_y = None
    return False


def _looks_like_big_op_sigma(glyph: GlyphBox, glyphs: Sequence[GlyphBox]) -> bool:
    """Detect uppercase Sigma U+03A3 functioning as an unsupported summation operator."""
    med_fs = max(1.0, glyph.font_size)
    for other in glyphs:
        if other.glyph_id == glyph.glyph_id:
            continue
        # Subscript/limit positioned immediately below/above Sigma or bracket `[` right after Sigma
        if (
            abs(other.cx - glyph.cx) <= 0.9 * med_fs
            and 0.3 * med_fs <= abs(other.cy - glyph.cy) <= 1.6 * med_fs
        ):
            return True
        if (
            0.0 <= other.x0 - glyph.x1 <= 0.9 * med_fs
            and abs(other.baseline_y - glyph.baseline_y) <= 0.6 * med_fs
            and (other.text in ("[", "(") or other.font_size <= 0.85 * med_fs)
        ):
            return True
    return False


def _has_bad_publisher_font_glyph(glyph: GlyphBox) -> bool:
    if is_unsupported_symbol_font(glyph.font_name, glyph.text):
        return True
    fn = glyph.font_name.lower().split("+", 1)[-1]
    if ("txsys" in fn or "pxsy" in fn) and glyph.text == "_":
        return True
    return False


def _is_valid_ascii_subscript_underscore(glyph: GlyphBox, glyphs: Sequence[GlyphBox]) -> bool:
    """Allow '_' ONLY as an explicit infix ASCII subscript operator (e.g. y_1) in clean fonts."""
    if len(glyph.text) != 1 or glyph.text != "_":
        return False
    fn = glyph.font_name.lower().split("+", 1)[-1]
    if "advtt" in fn or "advp" in fn or "txsys" in fn or "pxsy" in fn:
        return False
    y_tol = max(4.0, 0.5 * glyph.font_size)
    x_tol = max(12.0, 1.3 * glyph.font_size)
    has_left = any(
        other.glyph_id != glyph.glyph_id
        and (other.text.isalnum() or other.text in (")", "]"))
        and abs(other.baseline_y - glyph.baseline_y) <= y_tol
        and -2.0 <= (glyph.x0 - other.x1) <= x_tol
        for other in glyphs
    )
    has_right = any(
        other.glyph_id != glyph.glyph_id
        and (other.text.isalnum() or other.text in ("(", "{"))
        and abs(other.baseline_y - glyph.baseline_y) <= y_tol
        and -2.0 <= (other.x0 - glyph.x1) <= x_tol
        for other in glyphs
    )
    return has_left and has_right


def evaluate_region_pre_gate(
    region: MathRegionCandidate,
    *,
    allow_supported_compat_scripts: bool = True,
) -> GateCheckResult:
    """Validate raw glyphs/fonts of a MathRegionCandidate before AST construction."""
    if not region.glyphs:
        return GateCheckResult(
            passed=False,
            outcome=DecisionOutcome.INSUFFICIENT_GEOMETRY.value,
            reason="empty_region_glyphs",
            candidate_type="pre_gate",
        )

    if len(region.glyphs) > MAX_REGION_GLYPHS:
        return GateCheckResult(
            passed=False,
            outcome=DecisionOutcome.REJECTED.value,
            reason="complexity_guard_exceeded_max_region_glyphs",
            candidate_type="resource_guard",
            evidence={"glyph_count": len(region.glyphs), "max_region_glyphs": MAX_REGION_GLYPHS},
        )

    # Stage 15 C5a UI-05 Layer 1: enforce non-empty, unique glyph_ids within a region.
    seen_glyph_ids: set[str] = set()
    dup_glyph_ids: set[str] = set()
    for g in region.glyphs:
        gid = getattr(g, "glyph_id", None)
        if not isinstance(gid, str) or not gid:
            return GateCheckResult(
                passed=False,
                outcome=DecisionOutcome.INSUFFICIENT_GEOMETRY.value,
                reason="missing_glyph_id",
                candidate_type="pre_gate",
            )
        if gid in seen_glyph_ids:
            dup_glyph_ids.add(gid)
        else:
            seen_glyph_ids.add(gid)
    if dup_glyph_ids:
        return GateCheckResult(
            passed=False,
            outcome=DecisionOutcome.AMBIGUOUS.value,
            reason="duplicate_glyph_id_in_region",
            candidate_type="pre_gate",
            evidence={"duplicate_ids": sorted(dup_glyph_ids)},
        )

    if _has_ellipsis_sequence(region.glyphs, region.source_text):
        return GateCheckResult(
            passed=False,
            outcome=DecisionOutcome.UNSUPPORTED_STRUCTURE.value,
            reason="unsupported_ellipsis",
            candidate_type="pre_gate",
            evidence={"source_text": region.source_text[:80]},
        )

    non_ws = [g for g in region.glyphs if g.text and not g.text.isspace()]
    if non_ws and all(g.text in ("|", "\u2016") for g in non_ws):
        return GateCheckResult(
            passed=False,
            outcome=DecisionOutcome.AMBIGUOUS.value,
            reason="orphan_vertical_bar_glyph",
            candidate_type="pre_gate",
            evidence={"source_text": region.source_text[:40], "bar_count": len(non_ws)},
        )

    for g in region.glyphs:
        txt = g.text
        if not txt:
            continue

        for ch in txt:
            if ch.isspace():
                continue
            cp = ord(ch)
            if cp < 0x20:
                return GateCheckResult(
                    passed=False,
                    outcome=DecisionOutcome.UNSUPPORTED_STRUCTURE.value,
                    reason="control_character_glyph",
                    candidate_type="pre_gate",
                    evidence={"codepoint": f"U+{cp:04X}", "font_name": g.font_name},
                )
            if 0xE000 <= cp <= 0xF8FF:
                return GateCheckResult(
                    passed=False,
                    outcome=DecisionOutcome.UNSUPPORTED_STRUCTURE.value,
                    reason="pua_glyph_unsupported",
                    candidate_type="pre_gate",
                    evidence={"codepoint": f"U+{cp:04X}", "font_name": g.font_name},
                )
            if ch in _PUBLISHER_MOJIBAKE_CHARS:
                return GateCheckResult(
                    passed=False,
                    outcome=DecisionOutcome.UNSUPPORTED_STRUCTURE.value,
                    reason="publisher_mojibake_glyph",
                    candidate_type="pre_gate",
                    evidence={"codepoint": f"U+{cp:04X}", "char": ch, "font_name": g.font_name},
                )
            if ch in _UNSUPPORTED_MATH_CONSTRUCT_CHARS:
                return GateCheckResult(
                    passed=False,
                    outcome=DecisionOutcome.UNSUPPORTED_STRUCTURE.value,
                    reason="unsupported_math_operator_or_symbol",
                    candidate_type="pre_gate",
                    evidence={"codepoint": f"U+{cp:04X}", "char": ch},
                )
            if _has_combining_or_precomposed_accent(ch):
                return GateCheckResult(
                    passed=False,
                    outcome=DecisionOutcome.UNSUPPORTED_STRUCTURE.value,
                    reason="unsupported_accent_or_diacritic",
                    candidate_type="pre_gate",
                    evidence={"codepoint": f"U+{cp:04X}", "char": ch},
                )
            if ch == "_":
                if _is_valid_ascii_subscript_underscore(g, region.glyphs):
                    continue
                return GateCheckResult(
                    passed=False,
                    outcome=DecisionOutcome.UNSUPPORTED_STRUCTURE.value,
                    reason="corrupted_underscore_glyph",
                    candidate_type="pre_gate",
                    evidence={"font_name": g.font_name},
                )
            if ch == "\u03a3" and _looks_like_big_op_sigma(g, region.glyphs):
                return GateCheckResult(
                    passed=False,
                    outcome=DecisionOutcome.UNSUPPORTED_STRUCTURE.value,
                    reason="unsupported_big_operator_sigma",
                    candidate_type="pre_gate",
                    evidence={"codepoint": "U+03A3"},
                )
            if lookup_verified_glyph_mapping(g.font_name, ch) is not None:
                continue
            if _is_unicode_compat_script_codepoint(ch) or is_unmapped_unicode_compat_char(ch):
                if allow_supported_compat_scripts and is_supported_unicode_script_char(ch):
                    continue
                return GateCheckResult(
                    passed=False,
                    outcome=DecisionOutcome.UNSUPPORTED_STRUCTURE.value,
                    reason="unhandled_unicode_compat_script",
                    candidate_type="pre_gate",
                    evidence={"codepoint": f"U+{cp:04X}", "char": ch},
                )
            if (
                ch in _ALLOWED_ASCII_CHARS
                or ch in _SUPPORTED_REL_AND_OP_UNICODE
                or ch in _SUPPORTED_GREEK_CHARS
                or _is_math_alphanum_char(ch)
            ):
                continue
            return GateCheckResult(
                passed=False,
                outcome=DecisionOutcome.UNSUPPORTED_STRUCTURE.value,
                reason="unsupported_character_codepoint",
                candidate_type="pre_gate",
                evidence={"codepoint": f"U+{cp:04X}", "char": repr(ch), "font_name": g.font_name},
            )

        if _has_bad_publisher_font_glyph(g):
            return GateCheckResult(
                passed=False,
                outcome=DecisionOutcome.UNSUPPORTED_STRUCTURE.value,
                reason="unsupported_publisher_symbol_font_glyph",
                candidate_type="pre_gate",
                evidence={"glyph_id": g.glyph_id, "font_name": g.font_name, "text": repr(txt)},
            )

    return GateCheckResult(passed=True, candidate_type="pre_gate")


def _walk_ast_stats(
    node: MathNode,
    *,
    script_depth: int = 0,
    stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if stats is None:
        stats = {
            "symbol_names": [],
            "max_script_depth": 0,
            "script_count": 0,
            "has_interval": False,
            "has_matrix_or_aligned": False,
        }
    stats["max_script_depth"] = max(stats["max_script_depth"], script_depth)
    if isinstance(node, SymbolNode):
        stats["symbol_names"].append(node.name)
    elif isinstance(node, UnaryOpNode):
        _walk_ast_stats(node.operand, script_depth=script_depth, stats=stats)
    elif isinstance(node, BinaryOpNode):
        _walk_ast_stats(node.left, script_depth=script_depth, stats=stats)
        _walk_ast_stats(node.right, script_depth=script_depth, stats=stats)
    elif isinstance(node, RelationNode):
        _walk_ast_stats(node.left, script_depth=script_depth, stats=stats)
        _walk_ast_stats(node.right, script_depth=script_depth, stats=stats)
    elif isinstance(node, FractionNode):
        _walk_ast_stats(node.numerator, script_depth=script_depth, stats=stats)
        _walk_ast_stats(node.denominator, script_depth=script_depth, stats=stats)
    elif isinstance(node, ScriptNode):
        stats["script_count"] += 1
        _walk_ast_stats(node.base, script_depth=script_depth, stats=stats)
        if node.subscript is not None:
            _walk_ast_stats(node.subscript, script_depth=script_depth + 1, stats=stats)
        if node.superscript is not None:
            _walk_ast_stats(node.superscript, script_depth=script_depth + 1, stats=stats)
    elif isinstance(node, DelimitedNode):
        _walk_ast_stats(node.body, script_depth=script_depth, stats=stats)
    elif isinstance(node, IntervalNode):
        stats["has_interval"] = True
        _walk_ast_stats(node.lower, script_depth=script_depth, stats=stats)
        _walk_ast_stats(node.upper, script_depth=script_depth, stats=stats)
    elif isinstance(node, FunctionAppNode):
        _walk_ast_stats(node.callee, script_depth=script_depth, stats=stats)
        for arg in node.args:
            _walk_ast_stats(arg, script_depth=script_depth, stats=stats)
    elif isinstance(node, MatrixCellNode):
        if node.content is not None:
            _walk_ast_stats(node.content, script_depth=script_depth, stats=stats)
    elif isinstance(node, MatrixRowNode):
        for cell in node.cells:
            _walk_ast_stats(cell, script_depth=script_depth, stats=stats)
    elif isinstance(node, MatrixNode):
        stats["has_matrix_or_aligned"] = True
        for row in node.rows:
            _walk_ast_stats(row, script_depth=script_depth, stats=stats)
    elif isinstance(node, EquationLineNode):
        _walk_ast_stats(node.lhs, script_depth=script_depth, stats=stats)
        _walk_ast_stats(node.rhs, script_depth=script_depth, stats=stats)
    elif isinstance(node, AlignedEquationsNode):
        stats["has_matrix_or_aligned"] = True
        for ln in node.lines:
            _walk_ast_stats(ln, script_depth=script_depth, stats=stats)
    return stats


def _extract_prose_words_from_symbols(symbol_names: Sequence[str]) -> tuple[list[str], list[str]]:
    prose_words: list[str] = []
    stopwords_found: list[str] = []
    for name in symbol_names:
        low = name.lower()
        if low in _KNOWN_MATH_WORDS:
            continue
        if len(low) >= 3 and low.isalpha():
            prose_words.append(low)
            if low in _ENGLISH_STOPWORDS:
                stopwords_found.append(low)
    return prose_words, stopwords_found


def _strip_quoted_typst_strings(typst_output: str) -> str:
    """Remove string literals inside Typst op("...") or text(...) so delimiter count ignores quotes."""
    out: list[str] = []
    in_quote = False
    escape = False
    for ch in typst_output:
        if escape:
            escape = False
            continue
        if ch == "\\" and in_quote:
            escape = True
            continue
        if ch == '"':
            in_quote = not in_quote
            continue
        if not in_quote:
            out.append(ch)
    return "".join(out)


def evaluate_expression_post_gate(
    region: MathRegionCandidate,
    expr: MathExpression,
    typst_output: str,
    body_font_size: float | None = None,
) -> GateCheckResult:
    """Validate constructed MathExpression + rendered Typst output before acceptance."""
    stats = _walk_ast_stats(expr.root)
    sym_names: list[str] = stats["symbol_names"]

    for name in sym_names:
        if not name or "_" in name or "..." in name:
            return GateCheckResult(
                passed=False,
                outcome=DecisionOutcome.UNSUPPORTED_STRUCTURE.value,
                reason="invalid_symbol_name_in_ast",
                candidate_type="post_gate",
                evidence={"symbol_name": name},
            )
        for ch in name:
            if ord(ch) < 0x20 or (0xE000 <= ord(ch) <= 0xF8FF) or ch in _PUBLISHER_MOJIBAKE_CHARS:
                return GateCheckResult(
                    passed=False,
                    outcome=DecisionOutcome.UNSUPPORTED_STRUCTURE.value,
                    reason="corrupted_symbol_in_ast",
                    candidate_type="post_gate",
                    evidence={"symbol_name": name, "codepoint": f"U+{ord(ch):04X}"},
                )

    prose_words, stopwords_found = _extract_prose_words_from_symbols(sym_names)
    if stopwords_found or len(prose_words) >= 2:
        return GateCheckResult(
            passed=False,
            outcome=DecisionOutcome.REJECTED.value,
            reason="prose_contamination_in_ast",
            candidate_type="post_gate",
            evidence={"prose_words": prose_words[:10], "stopwords": stopwords_found[:5]},
        )

    # Reject operator-free non-math-font alphabetic prose label fabrications (e.g. S i g m o i d F u n c t i o n)
    if (
        isinstance(expr.root, BinaryOpNode)
        and sym_names
        and all(n.isascii() and n.isalpha() for n in sym_names)
        and not any(g.is_math_font for g in region.glyphs)
        and not any(g.text in ("=", "+", "-", "*", "/", "(", ")", "[", "]", "{", "}") for g in region.glyphs)
    ):
        joined_low = "".join(sym_names).lower()
        if len(joined_low) >= 5 and joined_low not in _KNOWN_MATH_WORDS:
            return GateCheckResult(
                passed=False,
                outcome=DecisionOutcome.REJECTED.value,
                reason="prose_label_implicit_mul_fabrication",
                candidate_type="post_gate",
                evidence={"joined_tokens": "".join(sym_names)[:60]},
            )

    # Reject standalone/unpaired bare vertical bars rendered as italic("|") outside conditional/matrix contexts
    if isinstance(expr.root, SymbolNode) and expr.root.name in ("|", "\u2016"):
        return GateCheckResult(
            passed=False,
            outcome=DecisionOutcome.AMBIGUOUS.value,
            reason="orphan_vertical_bar_glyph",
            candidate_type="post_gate",
            evidence={"typst_output": typst_output[:40]},
        )
    if '"|"' in typst_output or '"\u2016"' in typst_output:
        if not stats["has_matrix_or_aligned"]:
            # Unpaired bar leaked as literal italic("|") string instead of abs/norm delimiter
            return GateCheckResult(
                passed=False,
                outcome=DecisionOutcome.AMBIGUOUS.value,
                reason="orphan_vertical_bar_glyph",
                candidate_type="post_gate",
                evidence={"typst_output": typst_output[:80]},
            )

    if (not stats["has_matrix_or_aligned"]) and (
        stats["max_script_depth"] > 2 or stats["script_count"] > 10
    ):
        return GateCheckResult(
            passed=False,
            outcome=DecisionOutcome.AMBIGUOUS.value,
            reason="pathological_script_chain",
            candidate_type="post_gate",
            evidence={
                "max_script_depth": stats["max_script_depth"],
                "script_count": stats["script_count"],
            },
        )

    # Reject punctuation fabricated as superscript/subscript nodes (e.g. `1^(. 2)`)
    def _has_punctuation_script(node: Any) -> bool:
        if node is None:
            return False
        if isinstance(node, ScriptNode):
            for snode in (node.subscript, node.superscript):
                if isinstance(snode, SymbolNode) and snode.name in (".", ",", ";", ":"):
                    return True
                if isinstance(snode, BinaryOpNode) and isinstance(snode.left, SymbolNode) and snode.left.name in (".", ",", ";", ":"):
                    return True
        for attr in ("left", "right", "body", "base", "subscript", "superscript", "operand", "callee"):
            if hasattr(node, attr) and _has_punctuation_script(getattr(node, attr)):
                return True
        for seq_attr in ("args", "rows", "lines"):
            if hasattr(node, seq_attr):
                val = getattr(node, seq_attr)
                if isinstance(val, (tuple, list)):
                    for item in val:
                        if isinstance(item, (tuple, list)):
                            if any(_has_punctuation_script(x) for x in item):
                                return True
                        elif _has_punctuation_script(item):
                            return True
        return False

    if _has_punctuation_script(expr.root):
        return GateCheckResult(
            passed=False,
            outcome=DecisionOutcome.AMBIGUOUS.value,
            reason="punctuation_script_fabrication",
            candidate_type="post_gate",
            evidence={"typst_output": typst_output[:80]},
        )

    if not typst_output or not typst_output.strip():
        return GateCheckResult(
            passed=False,
            outcome=DecisionOutcome.REJECTED.value,
            reason="empty_typst_output",
            candidate_type="post_gate",
        )

    for ch in typst_output:
        cp = ord(ch)
        if (cp < 0x20 and ch not in ("\n", "\r", "\t")) or (0xE000 <= cp <= 0xF8FF) or ch in _PUBLISHER_MOJIBAKE_CHARS:
            return GateCheckResult(
                passed=False,
                outcome=DecisionOutcome.UNSUPPORTED_STRUCTURE.value,
                reason="corrupted_character_in_typst_output",
                candidate_type="post_gate",
                evidence={"codepoint": f"U+{cp:04X}", "typst_output": typst_output[:100]},
            )
    if (
        '"_"' in typst_output
        or "\u221a" in typst_output
        or "__" in typst_output
        or "_ " in typst_output
        or typst_output.startswith("_")
    ):
        return GateCheckResult(
            passed=False,
            outcome=DecisionOutcome.UNSUPPORTED_STRUCTURE.value,
            reason="corrupted_typst_construct",
            candidate_type="post_gate",
            evidence={"typst_output": typst_output[:100]},
        )

    stripped = _strip_quoted_typst_strings(typst_output)
    if not stats["has_interval"]:
        if stripped.count("(") != stripped.count(")"):
            return GateCheckResult(
                passed=False,
                outcome=DecisionOutcome.AMBIGUOUS.value,
                reason="unbalanced_parentheses_in_typst",
                candidate_type="post_gate",
                evidence={"typst_output": typst_output[:100]},
            )
        if stripped.count("[") != stripped.count("]"):
            return GateCheckResult(
                passed=False,
                outcome=DecisionOutcome.AMBIGUOUS.value,
                reason="unbalanced_brackets_in_typst",
                candidate_type="post_gate",
                evidence={"typst_output": typst_output[:100]},
            )

    est_body_sz = (
        float(body_font_size)
        if body_font_size is not None and body_font_size > 0.0
        else (float(statistics.median(g.font_size for g in region.glyphs)) if region.glyphs else 10.0)
    )
    sb_passed, sb_outcome, sb_reason, sb_ev = evaluate_semantic_boundary_post_gate(
        region, expr, typst_output, est_body_sz
    )
    if not sb_passed:
        return GateCheckResult(
            passed=False,
            outcome=sb_outcome,
            reason=sb_reason,
            candidate_type="semantic_boundary",
            evidence=sb_ev or {},
        )

    return GateCheckResult(passed=True, candidate_type="post_gate")
