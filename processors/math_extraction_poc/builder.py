"""Recursive MathIR AST builder converting grouped PDF geometry into audited MathExpressions."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import statistics
from typing import Any, Mapping, Sequence

import pymupdf as fitz

from processors.math_ir import (
    AlignedEquationsNode,
    BinaryOp,
    BinaryOpNode,
    ConstructionOrigin,
    DelimitedNode,
    DelimiterKind,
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
    RelationOp,
    ScriptNode,
    SourceProvenance,
    SymbolNode,
    SymbolStyle,
    UnaryOp,
    UnaryOpNode,
    math_ir_to_typst,
    validate_math_ir,
)
from processors.math_extraction_poc.cmex import assemble_cmex_delimiters
from processors.math_extraction_poc.gate import (
    MAX_REGION_GLYPHS,
    GateCheckResult,
    evaluate_expression_post_gate,
    evaluate_region_pre_gate,
)
from processors.math_extraction_poc.geometry import (
    decode_math_glyph,
    detect_math_regions,
    extract_raw_page_geometry,
    normalize_page_geometry,
)
from processors.math_extraction_poc.models import (
    DecisionOutcome,
    ExtractionDecision,
    GlyphBox,
    MathRegionCandidate,
    NormalizedPageGeometry,
    PageExtractionResult,
    RegionExtractionResult,
    VectorLine,
    union_bboxes,
)
from processors.math_extraction_poc.signed_exponent import (
    C5A_SIGN_CHARS,
    BaselineContext,
    SignedExponentError,
    build_baseline_context,
    build_glyph_lookup,
    evaluate_c5a_sign_position,
    inherit_baseline_context_if_coherent,
    resolve_baseline_context,
)
from processors.math_extraction_poc.structures import (
    detect_aligned_equation_lines,
    detect_fraction_candidates,
    detect_matrix_candidates,
)
from processors.math_extraction_poc.unicode_scripts import decode_unicode_script_char


_RELATION_CHAR_MAP: dict[str, str] = {
    "=": RelationOp.EQ.value,
    "≠": RelationOp.NE.value,
    "<": RelationOp.LT.value,
    ">": RelationOp.GT.value,
    "≤": RelationOp.LE.value,
    "≥": RelationOp.GE.value,
    "≈": RelationOp.APPROX.value,
    "≡": RelationOp.EQUIV.value,
    "∈": RelationOp.IN.value,
    "∉": RelationOp.NOTIN.value,
    "⊂": RelationOp.SUBSET.value,
    "⊆": RelationOp.SUBSETEQ.value,
    "→": RelationOp.TO.value,
    "⇒": RelationOp.IMPLIES.value,
    "⇔": RelationOp.IFF.value,
}

_BINARY_CHAR_MAP: dict[str, str] = {
    "+": BinaryOp.ADD.value,
    "-": BinaryOp.SUB.value,
    "−": BinaryOp.SUB.value,
    "*": BinaryOp.MUL.value,
    "·": BinaryOp.MUL.value,
    "∙": BinaryOp.MUL.value,
    "/": BinaryOp.DIV.value,
    "∘": BinaryOp.COMPOSE.value,
    "⊙": BinaryOp.HADAMARD.value,
    "⊗": BinaryOp.KRONECKER.value,
    "⊘": BinaryOp.HADAMARD_DIV.value,
    "∪": BinaryOp.UNION.value,
    "∩": BinaryOp.INTERSECT.value,
    "×": BinaryOp.CROSS.value,
}

_UNARY_CHAR_MAP: dict[str, str] = {
    "-": UnaryOp.NEG.value,
    "−": UnaryOp.NEG.value,
    "+": UnaryOp.POS.value,
    "¬": UnaryOp.NOT.value,
}

_SET_CONTEXT_CHARS = frozenset({"∈", "∉", "∪", "∩", "⊂", "⊆"})
_UPRIGHT_OPERATORS = frozenset(
    {
        "diag", "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan",
        "sinh", "cosh", "tanh", "log", "ln", "exp", "lim", "max", "min", "arg",
        "argmax", "argmin", "det", "tr", "dim", "ker", "deg", "rank", "sup", "inf",
        "mod", "sgn", "sign", "softmax", "sigmoid", "relu", "logistic", "uniform",
        "var", "cov", "grad", "div", "curl",
    }
)
_CLOSE_FOR_OPEN = {"(": ")", "[": "]", "{": "}"}
_DELIM_KIND_FOR_OPEN = {
    "(": DelimiterKind.PAREN.value,
    "[": DelimiterKind.BRACKET.value,
    "{": DelimiterKind.BRACE.value,
}


class _StructureUncertaintyError(Exception):
    """Raised when structural parsing encounters ambiguous or unsupported geometry."""

    def __init__(self, outcome: str, reason: str, candidate_type: str, evidence: dict[str, Any] | None = None) -> None:
        super().__init__(reason)
        self.outcome = outcome
        self.reason = reason
        self.candidate_type = candidate_type
        self.evidence = evidence or {}


@dataclass(frozen=True)
class _LayoutItem:
    kind: str  # "glyph" | "fraction" | "matrix" | "number" | "word"
    bbox: tuple[float, float, float, float]
    baseline_y: float
    font_size: float
    glyph: GlyphBox | None = None
    glyph_ids: tuple[str, ...] = ()
    text: str = ""
    node: MathNode | None = None


def _make_prov(
    page_number: int,
    bbox: tuple[float, float, float, float],
    source_text: str | None,
    block_id: str | None = None,
) -> SourceProvenance:
    return SourceProvenance(
        source_page=page_number,
        bbox=tuple(round(float(x), 3) for x in bbox),  # type: ignore[arg-type]
        source_text=source_text,
        block_id=block_id,
        origin=ConstructionOrigin.GEOMETRY_EXTRACTED.value,
    )


def _strip_trailing_equation_tag(
    glyphs: Sequence[GlyphBox],
    body_font_size: float,
) -> tuple[list[GlyphBox], str | None]:
    """Detach a right-aligned trailing `(1)` / `(2)` equation number from the main body."""
    if len(glyphs) < 4:
        return (list(glyphs), None)
    ordered = sorted(glyphs, key=lambda g: (g.x0, g.cy))
    if ordered[-1].text != ")":
        return (list(glyphs), None)

    open_idx = -1
    for i in range(len(ordered) - 2, -1, -1):
        if ordered[i].text == "(":
            open_idx = i
            break
    if open_idx <= 0:
        return (list(glyphs), None)

    inside = ordered[open_idx + 1 : -1]
    if not inside or not all(g.text.isdigit() for g in inside):
        return (list(glyphs), None)

    tag_y0 = min(g.y0 for g in ordered[open_idx:])
    tag_y1 = max(g.y1 for g in ordered[open_idx:])
    body_before = ordered[:open_idx]
    prev_x1 = max(g.x1 for g in body_before)
    tag_x0 = ordered[open_idx].x0
    gap = tag_x0 - prev_x1

    # Verify horizontal separation OR vertical centering relative to multi-row body
    if gap >= max(4.5, 0.45 * body_font_size):
        tag_cy = 0.5 * (tag_y0 + tag_y1)
        body_y0 = min(g.y0 for g in body_before)
        body_y1 = max(g.y1 for g in body_before)
        if body_y0 - 0.5 * body_font_size <= tag_cy <= body_y1 + 0.5 * body_font_size:
            tag_str = "".join(g.text for g in inside)
            return (body_before, tag_str)

    return (list(glyphs), None)


def _build_fraction_node_from_candidate(
    cand: Any,
    page_number: int,
    body_font_size: float,
    page_width: float,
    decisions_out: list[ExtractionDecision],
    region_id: str,
    block_id: str | None,
    has_set_context: bool,
    parent_baseline_context: BaselineContext | None = None,
) -> FractionNode:
    num_node = _build_node_from_geometry(
        cand.numerator_glyphs,
        cand.numerator_lines,
        page_number=page_number,
        body_font_size=body_font_size,
        page_width=page_width,
        decisions_out=decisions_out,
        region_id=f"{region_id}_num",
        block_id=block_id,
        has_set_context=has_set_context,
        structural_context_kind="NESTED_FRACTION",
        parent_baseline_context=parent_baseline_context,
    )
    den_node = _build_node_from_geometry(
        cand.denominator_glyphs,
        cand.denominator_lines,
        page_number=page_number,
        body_font_size=body_font_size,
        page_width=page_width,
        decisions_out=decisions_out,
        region_id=f"{region_id}_den",
        block_id=block_id,
        has_set_context=has_set_context,
        structural_context_kind="NESTED_FRACTION",
        parent_baseline_context=parent_baseline_context,
    )
    src_txt = "".join(g.text for g in cand.numerator_glyphs) + " / " + "".join(g.text for g in cand.denominator_glyphs)
    return FractionNode(
        numerator=num_node,
        denominator=den_node,
        style="display",
        provenance=_make_prov(page_number, cand.bbox, src_txt, block_id),
    )


def _build_matrix_node_from_candidate(
    cand: Any,
    page_number: int,
    body_font_size: float,
    page_width: float,
    decisions_out: list[ExtractionDecision],
    region_id: str,
    block_id: str | None,
    has_set_context: bool,
    parent_baseline_context: BaselineContext | None = None,
) -> MatrixNode:
    rows_built: list[MatrixRowNode] = []
    for r_idx, row_cells in enumerate(cand.rows):
        cells_built: list[MatrixCellNode] = []
        for c_idx, cell_glyphs in enumerate(row_cells):
            if cell_glyphs is None:
                cells_built.append(MatrixCellNode(content=None, provenance=None))
            else:
                cell_bb = union_bboxes([g.bbox for g in cell_glyphs])
                cell_txt = "".join(g.text for g in cell_glyphs)
                cell_node = _build_node_from_geometry(
                    cell_glyphs,
                    (),
                    page_number=page_number,
                    body_font_size=body_font_size,
                    page_width=page_width,
                    decisions_out=decisions_out,
                    region_id=f"{region_id}_r{r_idx}c{c_idx}",
                    block_id=block_id,
                    has_set_context=has_set_context,
                    structural_context_kind="MATRIX_CELL",
                    parent_baseline_context=parent_baseline_context,
                )
                cells_built.append(
                    MatrixCellNode(
                        content=cell_node,
                        provenance=_make_prov(page_number, cell_bb, cell_txt, block_id),
                    )
                )
        row_boxes = [c.provenance.bbox for c in cells_built if c.provenance and c.provenance.bbox]
        row_bb = union_bboxes(row_boxes) if row_boxes else cand.bbox
        rows_built.append(
            MatrixRowNode(
                cells=tuple(cells_built),
                provenance=_make_prov(page_number, row_bb, None, block_id),
            )
        )
    return MatrixNode(
        rows=tuple(rows_built),
        delim=cand.delim,
        provenance=_make_prov(page_number, cand.bbox, None, block_id),
    )


def _glyph_to_atom_node(g: GlyphBox, page_number: int) -> MathNode:
    sym_name, sym_style = decode_math_glyph(g.text, g.font_name, g.font_flags)
    prov = _make_prov(page_number, g.bbox, g.text, g.block_id)
    if len(sym_name) == 1 and sym_name.isascii() and sym_name.isdigit():
        return NumberNode(value=sym_name, provenance=prov)
    return SymbolNode(name=sym_name, style=sym_style, provenance=prov)


def _coalesce_adjacent_digits_and_ops(
    items: Sequence[_LayoutItem],
    page_number: int,
    body_font_size: float,
    block_id: str | None,
) -> list[_LayoutItem]:
    """Merge contiguous digit literals (e.g. '12') and multi-letter upright math ops (e.g. 'diag')."""
    if not items:
        return []
    out: list[_LayoutItem] = []
    i = 0
    while i < len(items):
        cur = items[i]
        # Merge adjacent same-baseline ASCII numeric literals including decimal point (`2.2`, `1.95`)
        if cur.kind == "glyph" and cur.text.isascii() and cur.text.isdigit():
            group = [cur]
            j = i + 1
            saw_dot = False
            while j < len(items):
                nxt = items[j]
                same_line_close = (
                    nxt.kind == "glyph"
                    and abs(nxt.baseline_y - group[-1].baseline_y) <= max(1.5, 0.15 * cur.font_size)
                    and abs(nxt.font_size - cur.font_size) <= 1.5
                    and (nxt.bbox[0] - group[-1].bbox[2]) <= max(3.0, 0.35 * cur.font_size)
                )
                if same_line_close and nxt.text.isascii() and nxt.text.isdigit():
                    group.append(nxt)
                    j += 1
                elif (
                    same_line_close
                    and (not saw_dot)
                    and nxt.text == "."
                    and (j + 1) < len(items)
                    and items[j + 1].kind == "glyph"
                    and items[j + 1].text.isascii()
                    and items[j + 1].text.isdigit()
                    and (items[j + 1].bbox[0] - nxt.bbox[2]) <= max(3.0, 0.35 * cur.font_size)
                ):
                    saw_dot = True
                    group.append(nxt)
                    j += 1
                else:
                    break
            if len(group) > 1:
                bb = union_bboxes([x.bbox for x in group])
                val = "".join(x.text for x in group)
                out.append(
                    _LayoutItem(
                        kind="number",
                        bbox=bb,
                        baseline_y=group[0].baseline_y,
                        font_size=group[0].font_size,
                        glyph_ids=tuple(gid for x in group for gid in x.glyph_ids),
                        text=val,
                        node=NumberNode(value=val, provenance=_make_prov(page_number, bb, val, block_id)),
                    )
                )
                i = j
                continue

        # Merge known upright ASCII operator runs (e.g. d-i-a-g) on same baseline
        if cur.kind == "glyph" and cur.text.isascii() and cur.text.isalpha():
            word_group = [cur]
            j = i + 1
            while j < len(items):
                nxt = items[j]
                if (
                    nxt.kind == "glyph"
                    and nxt.text.isascii()
                    and nxt.text.isalpha()
                    and abs(nxt.baseline_y - word_group[-1].baseline_y) <= max(1.5, 0.15 * cur.font_size)
                    and abs(nxt.font_size - cur.font_size) <= 1.0
                    and (nxt.bbox[0] - word_group[-1].bbox[2]) <= max(2.2, 0.25 * cur.font_size)
                ):
                    word_group.append(nxt)
                    j += 1
                else:
                    break
            candidate_word = "".join(x.text for x in word_group)
            if len(word_group) >= 2 and candidate_word.lower() in _UPRIGHT_OPERATORS:
                bb = union_bboxes([x.bbox for x in word_group])
                out.append(
                    _LayoutItem(
                        kind="word",
                        bbox=bb,
                        baseline_y=word_group[0].baseline_y,
                        font_size=word_group[0].font_size,
                        glyph_ids=tuple(gid for x in word_group for gid in x.glyph_ids),
                        text=candidate_word,
                        node=SymbolNode(
                            name=candidate_word,
                            style=SymbolStyle.UPRIGHT.value,
                            provenance=_make_prov(page_number, bb, candidate_word, block_id),
                        ),
                    )
                )
                i = j
                continue

        out.append(cur)
        i += 1
    return out


def _is_non_script_operator_item(item: _LayoutItem) -> bool:
    if item.kind != "glyph":
        return False
    return (
        item.text in _RELATION_CHAR_MAP
        or item.text in _BINARY_CHAR_MAP
        or item.text in (",", ".", ";", ":", "(", ")", "[", "]", "{", "}")
    )


def _looks_like_superscript(item: _LayoutItem, base: _LayoutItem) -> bool:
    dy_base = base.baseline_y - item.baseline_y
    if dy_base <= 0.0:
        return False
    base_h = base.bbox[3] - base.bbox[1]
    dy_cy = (0.5 * (base.bbox[1] + base.bbox[3])) - (0.5 * (item.bbox[1] + item.bbox[3]))
    smaller = item.font_size <= 0.90 * base.font_size
    if isinstance(base, _LayoutItem) and base.kind == "fraction":
        bar_cy = 0.5 * (base.bbox[1] + base.bbox[3])
        item_cy = 0.5 * (item.bbox[1] + item.bbox[3])
        return item_cy < bar_cy - 0.10 * base.font_size and item.font_size <= 0.92 * base.font_size
    if base_h <= 1.65 * base.font_size:
        if item.font_size > 1.05 * base.font_size:
            return False
        if dy_base > 1.05 * base.font_size:
            return False
        if item.bbox[3] < base.bbox[1] - 0.35 * base.font_size or item.bbox[3] > base.bbox[3] + 0.05 * base.font_size:
            return False
    return (smaller and (dy_base >= 0.16 * base.font_size or dy_cy >= 0.15 * base.font_size)) or (
        dy_base >= 0.34 * base.font_size
    )


def _looks_like_subscript(item: _LayoutItem, base: _LayoutItem) -> bool:
    dy_base = item.baseline_y - base.baseline_y
    if dy_base <= 0.0:
        return False
    base_h = base.bbox[3] - base.bbox[1]
    dy_cy = (0.5 * (item.bbox[1] + item.bbox[3])) - (0.5 * (base.bbox[1] + base.bbox[3]))
    smaller = item.font_size <= 0.90 * base.font_size
    if base_h <= 1.65 * base.font_size:
        if item.font_size > 1.05 * base.font_size:
            return False
        if dy_base > 0.85 * base.font_size:
            return False
        if item.bbox[1] > base.bbox[3] + 0.25 * base.font_size or item.bbox[1] < base.bbox[1] - 0.05 * base.font_size:
            return False
    return (smaller and (dy_base >= 0.12 * base.font_size or dy_cy >= 0.12 * base.font_size)) or (
        dy_base >= 0.30 * base.font_size
    )


class _ScriptAttachment:
    """Intermediate AST/box item representing a base item paired with 2D or ASCII scripts."""

    def __init__(
        self,
        base: MathNode | list[_LayoutItem],
        bbox: tuple[float, float, float, float],
        baseline_y: float,
        font_size: float,
        sub_items: list[_LayoutItem] | None = None,
        sup_items: list[_LayoutItem] | None = None,
    ) -> None:
        self.base = base
        self.bbox = bbox
        self.baseline_y = baseline_y
        self.font_size = font_size
        self.sub_items = sub_items or []
        self.sup_items = sup_items or []


class _BracketedGroupItem:
    """Resolved bracket/delimiter AST group usable as a base for trailing scripts (e.g. `(frac(b,c))^a`)."""

    def __init__(
        self,
        node: MathNode,
        bbox: tuple[float, float, float, float],
        baseline_y: float,
        font_size: float,
    ) -> None:
        self.node = node
        self.bbox = bbox
        self.baseline_y = baseline_y
        self.font_size = font_size


def _group_scripts_and_expressions(
    items: Sequence[_LayoutItem],
    *,
    page_number: int,
    body_font_size: float,
    decisions_out: list[ExtractionDecision],
    region_id: str,
    block_id: str | None,
    has_set_context: bool,
    glyph_lookup: Mapping[str, GlyphBox] | None = None,
    baseline_context: BaselineContext | None = None,
) -> MathNode:
    """Parse nested delimiters, intervals, function calls, 2D/ASCII scripts, and operators."""
    if not items:
        raise _StructureUncertaintyError(
            DecisionOutcome.INSUFFICIENT_GEOMETRY.value,
            "empty_token_sequence",
            "expression",
        )

    tokens = list(items)

    # Recursively collapse matched outer delimiter spans first so `(frac(b, c))^a` has a valid base box
    def _collapse_delimiters_and_scripts(seq: list[_LayoutItem]) -> list[_LayoutItem | _BracketedGroupItem | _ScriptAttachment]:
        collapsed: list[_LayoutItem | _BracketedGroupItem | _ScriptAttachment] = []
        idx = 0
        while idx < len(seq):
            cur = seq[idx]
            if cur.kind == "glyph" and cur.text in _CLOSE_FOR_OPEN:
                open_ch = cur.text
                close_ch = _CLOSE_FOR_OPEN[open_ch]
                # Find matching closing delimiter supporting asymmetric intervals like `[0, 1)`
                depth = 1
                j = idx + 1
                close_idx = -1
                actual_close_ch = close_ch
                comma_positions: list[int] = []
                while j < len(seq):
                    t = seq[j]
                    if t.kind == "glyph":
                        if t.text in _CLOSE_FOR_OPEN:
                            depth += 1
                        elif t.text in (")", "]", "}"):
                            depth -= 1
                            if depth == 0:
                                if t.text == close_ch or (open_ch in ("[", "(") and t.text in (")", "]")):
                                    close_idx = j
                                    actual_close_ch = t.text
                                break
                        elif t.text == "," and depth == 1:
                            comma_positions.append(j)
                    j += 1

                if close_idx == -1:
                    raise _StructureUncertaintyError(
                        DecisionOutcome.AMBIGUOUS.value,
                        "unmatched_delimiter",
                        "delimiter",
                        {"open_delimiter": open_ch, "glyph_id": cur.glyph_ids},
                    )

                # Reject mixed mismatched non-interval pairs like `[a + b)` with no comma
                if actual_close_ch != close_ch and len(comma_positions) != 1:
                    raise _StructureUncertaintyError(
                        DecisionOutcome.AMBIGUOUS.value,
                        "mismatched_delimiter_pair",
                        "delimiter",
                        {"open": open_ch, "close": actual_close_ch},
                    )

                span_bbox = union_bboxes([seq[k].bbox for k in range(idx, close_idx + 1)])
                inner = seq[idx + 1 : close_idx]
                span_baseline = cur.baseline_y
                span_fs = cur.font_size

                if comma_positions:
                    # Split into comma-separated argument subtrees
                    split_pts = [idx] + comma_positions + [close_idx]
                    arg_nodes: list[MathNode] = []
                    for s_i in range(len(split_pts) - 1):
                        sub_slice = seq[split_pts[s_i] + 1 : split_pts[s_i + 1]]
                        arg_nodes.append(
                            _group_scripts_and_expressions(
                                sub_slice,
                                page_number=page_number,
                                body_font_size=body_font_size,
                                decisions_out=decisions_out,
                                region_id=f"{region_id}_arg{s_i}",
                                block_id=block_id,
                                has_set_context=has_set_context,
                                glyph_lookup=glyph_lookup,
                                baseline_context=inherit_baseline_context_if_coherent(
                                    build_baseline_context(
                                        sub_slice,
                                        body_font_size=body_font_size,
                                        structural_context_kind="BRACKETED_GROUP",
                                    ),
                                    sub_slice,
                                    baseline_context,
                                    body_font_size=body_font_size,
                                    structural_context_kind="BRACKETED_GROUP",
                                ),
                            )
                        )
                else:
                    arg_nodes = [
                        _group_scripts_and_expressions(
                            inner,
                            page_number=page_number,
                            body_font_size=body_font_size,
                            decisions_out=decisions_out,
                            region_id=f"{region_id}_grp{idx}",
                            block_id=block_id,
                            has_set_context=has_set_context,
                            glyph_lookup=glyph_lookup,
                            baseline_context=inherit_baseline_context_if_coherent(
                                build_baseline_context(
                                    inner,
                                    body_font_size=body_font_size,
                                    structural_context_kind="BRACKETED_GROUP",
                                ),
                                inner,
                                baseline_context,
                                body_font_size=body_font_size,
                                structural_context_kind="BRACKETED_GROUP",
                            ),
                        )
                    ]

                prev_is_callee = bool(collapsed) and _is_function_callee_candidate(collapsed[-1])
                if open_ch == "(" and prev_is_callee:
                    callee_node = _item_to_math_node(
                        collapsed.pop(),
                        page_number=page_number,
                        body_font_size=body_font_size,
                        decisions_out=decisions_out,
                        region_id=region_id,
                        block_id=block_id,
                        has_set_context=has_set_context,
                    )
                    if isinstance(callee_node, DelimitedNode) and callee_node.kind == DelimiterKind.PAREN.value:
                        callee_node = callee_node.body
                    fn_bb = union_bboxes([callee_node.provenance.bbox, span_bbox]) if callee_node.provenance and callee_node.provenance.bbox else span_bbox
                    node: MathNode = FunctionAppNode(
                        callee=callee_node,
                        args=tuple(arg_nodes),
                        delimiters=DelimiterKind.PAREN.value,
                        provenance=_make_prov(page_number, fn_bb, None, block_id),
                    )
                elif len(comma_positions) == 1 and open_ch in ("[", "(") and actual_close_ch in ("]", ")"):
                    is_asymmetric = (open_ch == "[" and actual_close_ch == ")") or (
                        open_ch == "(" and actual_close_ch == "]"
                    )
                    if is_asymmetric or has_set_context:
                        node = IntervalNode(
                            lower=arg_nodes[0],
                            upper=arg_nodes[1],
                            left_closed=(open_ch == "["),
                            right_closed=(actual_close_ch == "]"),
                            provenance=_make_prov(page_number, span_bbox, None, block_id),
                        )
                        decisions_out.append(
                            ExtractionDecision(
                                decision_id=f"{region_id}_iv_{idx}",
                                candidate_type="interval",
                                outcome=DecisionOutcome.ACCEPTED.value,
                                source_glyph_ids=cur.glyph_ids + seq[close_idx].glyph_ids,
                                source_bboxes=(span_bbox,),
                                evidence={
                                    "left_closed": open_ch == "[",
                                    "right_closed": actual_close_ch == "]",
                                    "asymmetric": is_asymmetric,
                                    "set_context": has_set_context,
                                },
                                confidence=0.90,
                                constructed_node_type="IntervalNode",
                                validation_status="pending_builder",
                            )
                        )
                    elif open_ch == "[" and actual_close_ch == "]":
                        # Without set context or asymmetry, numeric `[0, 1]` could be ambiguous vs tuple/vector; record decision
                        node = IntervalNode(
                            lower=arg_nodes[0],
                            upper=arg_nodes[1],
                            left_closed=True,
                            right_closed=True,
                            provenance=_make_prov(page_number, span_bbox, None, block_id),
                        )
                    else:
                        raise _StructureUncertaintyError(
                            DecisionOutcome.AMBIGUOUS.value,
                            "ambiguous_parenthesized_pair_vs_open_interval",
                            "interval_or_tuple",
                            {"open": open_ch, "close": actual_close_ch},
                        )
                else:
                    if actual_close_ch != close_ch:
                        raise _StructureUncertaintyError(
                            DecisionOutcome.AMBIGUOUS.value,
                            "mismatched_delimiter_pair",
                            "delimiter",
                        )
                    node = DelimitedNode(
                        kind=_DELIM_KIND_FOR_OPEN[open_ch],
                        body=arg_nodes[0],
                        provenance=_make_prov(page_number, span_bbox, None, block_id),
                    )
                    # Record brace normalization explicitly when `{` and `}` matched
                    decisions_out.append(
                        ExtractionDecision(
                            decision_id=f"{region_id}_dl_{idx}",
                            candidate_type="delimiter",
                            outcome=DecisionOutcome.ACCEPTED.value,
                            source_glyph_ids=cur.glyph_ids + seq[close_idx].glyph_ids,
                            source_bboxes=(span_bbox,),
                            evidence={"kind": _DELIM_KIND_FOR_OPEN[open_ch]},
                            confidence=0.93,
                            constructed_node_type="DelimitedNode",
                            validation_status="pending_builder",
                        )
                    )

                collapsed.append(_BracketedGroupItem(node=node, bbox=span_bbox, baseline_y=span_baseline, font_size=span_fs))
                idx = close_idx + 1
                continue

            if cur.kind == "glyph" and cur.text in ("|", "\u2016"):
                bar_ch = cur.text
                p_depth = 0
                bar_positions: list[int] = [idx]
                j = idx + 1
                while j < len(seq):
                    t = seq[j]
                    if t.kind == "glyph":
                        if t.text in _CLOSE_FOR_OPEN:
                            p_depth += 1
                        elif t.text in (")", "]", "}"):
                            p_depth -= 1
                            if p_depth < 0:
                                break
                        elif p_depth == 0 and t.text == bar_ch:
                            bar_positions.append(j)
                    j += 1

                if len(bar_positions) < 2 or len(bar_positions) % 2 != 0:
                    raise _StructureUncertaintyError(
                        DecisionOutcome.AMBIGUOUS.value,
                        "ambiguous_bar_delimiter_pairing",
                        "delimiter",
                        {"bar": bar_ch, "count": len(bar_positions)},
                    )

                close_idx = bar_positions[1]
                if close_idx == idx + 1:
                    raise _StructureUncertaintyError(
                        DecisionOutcome.AMBIGUOUS.value,
                        "empty_bar_delimiter_interior",
                        "delimiter",
                        {"bar": bar_ch},
                    )

                if len(bar_positions) >= 4:
                    sep_tok = seq[close_idx + 1] if (close_idx + 1) < len(seq) else None
                    sep_ok = (
                        sep_tok is not None
                        and sep_tok.kind == "glyph"
                        and (sep_tok.text in _BINARY_CHAR_MAP or sep_tok.text in _RELATION_CHAR_MAP or sep_tok.text == ",")
                    )
                    if not sep_ok:
                        raise _StructureUncertaintyError(
                            DecisionOutcome.AMBIGUOUS.value,
                            "ambiguous_nested_bar_delimiters",
                            "delimiter",
                            {"bar": bar_ch, "count": len(bar_positions)},
                        )

                span_bbox = union_bboxes([seq[k].bbox for k in range(idx, close_idx + 1)])
                body_node = _group_scripts_and_expressions(
                    seq[idx + 1 : close_idx],
                    page_number=page_number,
                    body_font_size=body_font_size,
                    decisions_out=decisions_out,
                    region_id=f"{region_id}_bar{idx}",
                    block_id=block_id,
                    has_set_context=has_set_context,
                    glyph_lookup=glyph_lookup,
                    baseline_context=inherit_baseline_context_if_coherent(
                        build_baseline_context(
                            seq[idx + 1 : close_idx],
                            body_font_size=body_font_size,
                            structural_context_kind="BRACKETED_GROUP",
                        ),
                        seq[idx + 1 : close_idx],
                        baseline_context,
                        body_font_size=body_font_size,
                        structural_context_kind="BRACKETED_GROUP",
                    ),
                )
                delim_kind = DelimiterKind.BAR.value if bar_ch == "|" else DelimiterKind.DOUBLE_BAR.value
                node = DelimitedNode(
                    kind=delim_kind,
                    body=body_node,
                    provenance=_make_prov(page_number, span_bbox, None, block_id),
                )
                decisions_out.append(
                    ExtractionDecision(
                        decision_id=f"{region_id}_dl_{idx}",
                        candidate_type="delimiter",
                        outcome=DecisionOutcome.ACCEPTED.value,
                        source_glyph_ids=cur.glyph_ids + seq[close_idx].glyph_ids,
                        source_bboxes=(span_bbox,),
                        evidence={"kind": delim_kind, "bar_char": bar_ch},
                        confidence=0.91,
                        constructed_node_type="DelimitedNode",
                        validation_status="pending_builder",
                    )
                )
                collapsed.append(_BracketedGroupItem(node=node, bbox=span_bbox, baseline_y=cur.baseline_y, font_size=cur.font_size))
                idx = close_idx + 1
                continue

            if cur.kind == "glyph" and cur.text in (")", "]", "}"):
                raise _StructureUncertaintyError(
                    DecisionOutcome.AMBIGUOUS.value,
                    "unmatched_closing_delimiter",
                    "delimiter",
                    {"close_delimiter": cur.text},
                )

            collapsed.append(cur)
            idx += 1

        # Second pass on collapsed sequence: bind 2D displaced scripts and explicit ASCII `_`/`^` scripts
        scripted: list[_LayoutItem | _BracketedGroupItem | _ScriptAttachment] = []
        s_idx = 0
        while s_idx < len(collapsed):
            tok = collapsed[s_idx]
            # Stage 15 C5a signed-exponent integrity checkpoint (Draft v4 §11.2 + rev3-rev8).
            if (
                isinstance(tok, _LayoutItem)
                and tok.kind == "glyph"
                and tok.text in C5A_SIGN_CHARS
            ):
                c5a_res = evaluate_c5a_sign_position(
                    collapsed,
                    s_idx,
                    glyph_lookup=glyph_lookup,
                    baseline_context=baseline_context,
                    layout_item_cls=_LayoutItem,
                    script_attachment_cls=_ScriptAttachment,
                )
                if c5a_res.action == "FAIL_CLOSED":
                    raise _StructureUncertaintyError(
                        c5a_res.outcome or DecisionOutcome.AMBIGUOUS.value,
                        c5a_res.reason or "c5a_fail_closed",
                        "signed_exponent",
                        {**c5a_res.evidence, "rule_id": c5a_res.rule_id},
                    )

            # Handle explicit ASCII script operator (`x _ i`, `x ^ 2`)
            if (
                isinstance(tok, _LayoutItem)
                and tok.kind == "glyph"
                and tok.text in ("_", "^")
                and scripted
                and (s_idx + 1) < len(collapsed)
            ):
                base_obj = scripted[-1]
                arg_obj = collapsed[s_idx + 1]
                sub_items = [arg_obj] if tok.text == "_" else []  # type: ignore[list-item]
                sup_items = [arg_obj] if tok.text == "^" else []  # type: ignore[list-item]
                if isinstance(base_obj, _ScriptAttachment):
                    if tok.text == "_":
                        base_obj.sub_items.extend(sub_items)
                    else:
                        base_obj.sup_items.extend(sup_items)
                    base_obj.bbox = union_bboxes([base_obj.bbox, arg_obj.bbox])
                else:
                    att = _ScriptAttachment(
                        base=_item_to_math_node(
                            base_obj,
                            page_number=page_number,
                            body_font_size=body_font_size,
                            decisions_out=decisions_out,
                            region_id=region_id,
                            block_id=block_id,
                            has_set_context=has_set_context,
                        ),
                        bbox=union_bboxes([base_obj.bbox, arg_obj.bbox]),
                        baseline_y=base_obj.baseline_y,
                        font_size=base_obj.font_size,
                        sub_items=sub_items,
                        sup_items=sup_items,
                    )
                    scripted[-1] = att
                decisions_out.append(
                    ExtractionDecision(
                        decision_id=f"{region_id}_scr_asc_{s_idx}",
                        candidate_type="script",
                        outcome=DecisionOutcome.ACCEPTED.value,
                        source_glyph_ids=tok.glyph_ids,
                        source_bboxes=(union_bboxes([base_obj.bbox, arg_obj.bbox]),),
                        evidence={"script_mode": "ascii_operator", "operator": tok.text},
                        confidence=0.90,
                        constructed_node_type="ScriptNode",
                        validation_status="pending_builder",
                    )
                )
                s_idx += 2
                continue

            # Handle explicit Unicode compatibility superscript/subscript runs (`x²`, `e⁻ᶻ`, `yᵢ`)
            if (
                isinstance(tok, _LayoutItem)
                and tok.kind == "glyph"
                and len(tok.text) == 1
                and decode_unicode_script_char(tok.text) is not None
            ):
                decoded0 = decode_unicode_script_char(tok.text)
                assert decoded0 is not None
                role0, _ = decoded0
                compat_run: list[tuple[_LayoutItem, str]] = [(tok, decoded0[1])]
                k = s_idx + 1
                while k < len(collapsed):
                    nxt = collapsed[k]
                    if isinstance(nxt, _LayoutItem) and nxt.kind == "glyph" and len(nxt.text) == 1:
                        dec_nxt = decode_unicode_script_char(nxt.text)
                        if dec_nxt is not None and dec_nxt[0] == role0:
                            compat_run.append((nxt, dec_nxt[1]))
                            k += 1
                            continue
                    break

                if not scripted or _is_operator_like_collapsed(scripted[-1]):
                    raise _StructureUncertaintyError(
                        DecisionOutcome.AMBIGUOUS.value,
                        "dangling_unicode_compat_script",
                        "script",
                        {"role": role0, "raw_chars": "".join(item.text for item, _ in compat_run)},
                    )

                base_obj = scripted[-1]
                mapped_raw_items: list[_LayoutItem] = []
                for src_item, ascii_ch in compat_run:
                    mapped_g = (
                        replace(src_item.glyph, text=ascii_ch, source_text=src_item.text)
                        if src_item.glyph is not None
                        else None
                    )
                    mapped_raw_items.append(
                        _LayoutItem(
                            kind="glyph",
                            bbox=src_item.bbox,
                            baseline_y=src_item.baseline_y,
                            font_size=src_item.font_size,
                            glyph=mapped_g,
                            glyph_ids=src_item.glyph_ids,
                            text=ascii_ch,
                        )
                    )
                run_items = _coalesce_adjacent_digits_and_ops(mapped_raw_items, page_number, body_font_size, block_id)
                is_sup_compat = role0 == "superscript"
                if isinstance(base_obj, _ScriptAttachment):
                    if is_sup_compat:
                        base_obj.sup_items.extend(run_items)
                    else:
                        base_obj.sub_items.extend(run_items)
                    base_obj.bbox = union_bboxes([base_obj.bbox] + [r.bbox for r in run_items])
                else:
                    base_node = _item_to_math_node(
                        base_obj,
                        page_number=page_number,
                        body_font_size=body_font_size,
                        decisions_out=decisions_out,
                        region_id=region_id,
                        block_id=block_id,
                        has_set_context=has_set_context,
                    )
                    scripted[-1] = _ScriptAttachment(
                        base=base_node,
                        bbox=union_bboxes([base_obj.bbox] + [r.bbox for r in run_items]),
                        baseline_y=base_obj.baseline_y,
                        font_size=base_obj.font_size,
                        sub_items=[] if is_sup_compat else run_items,
                        sup_items=run_items if is_sup_compat else [],
                    )
                decisions_out.append(
                    ExtractionDecision(
                        decision_id=f"{region_id}_scr_compat_{s_idx}",
                        candidate_type="script",
                        outcome=DecisionOutcome.ACCEPTED.value,
                        source_glyph_ids=tuple(gid for r in run_items for gid in r.glyph_ids),
                        source_bboxes=(union_bboxes([r.bbox for r in run_items]),),
                        evidence={
                            "script_mode": "unicode_compat_script",
                            "role": role0,
                            "raw_chars": "".join(item.text for item, _ in compat_run),
                            "decoded_chars": "".join(ch for _, ch in compat_run),
                        },
                        confidence=0.92,
                        constructed_node_type="ScriptNode",
                        validation_status="pending_builder",
                    )
                )
                s_idx = k
                continue

            # Check 2D baseline-displaced subscript / superscript following a base atom/group/fraction
            if scripted and not _is_operator_like_collapsed(scripted[-1]) and isinstance(tok, _LayoutItem) and not _is_non_script_operator_item(tok):
                base_obj = scripted[-1]
                # Allow attaching if item sits close horizontally to base or aligns with previous attached script
                ref_x1 = base_obj.bbox[2]
                horiz_ok = -0.20 * base_obj.font_size <= (tok.bbox[0] - ref_x1) <= 0.60 * base_obj.font_size
                if not horiz_ok and isinstance(base_obj, _ScriptAttachment):
                    ref_script_x0 = min(
                        [it.bbox[0] for it in (base_obj.sub_items + base_obj.sup_items)] or [ref_x1]
                    )
                    horiz_ok = abs(tok.bbox[0] - ref_script_x0) <= 0.45 * base_obj.font_size

                if horiz_ok and (_looks_like_superscript(tok, base_obj) or _looks_like_subscript(tok, base_obj)):  # type: ignore[arg-type]
                    is_sup = _looks_like_superscript(tok, base_obj)  # type: ignore[arg-type]
                    run_items: list[_LayoutItem] = [tok]
                    k = s_idx + 1
                    while k < len(collapsed):
                        nxt = collapsed[k]
                        if (
                            isinstance(nxt, _LayoutItem)
                            and not _is_non_script_operator_item(nxt)
                            and abs(nxt.baseline_y - tok.baseline_y) <= max(1.8, 0.25 * base_obj.font_size)
                            and abs(nxt.font_size - tok.font_size) <= 1.2
                            and -0.1 * tok.font_size <= (nxt.bbox[0] - run_items[-1].bbox[2]) <= 0.55 * tok.font_size
                        ):
                            run_items.append(nxt)
                            k += 1
                        else:
                            break

                    if isinstance(base_obj, _ScriptAttachment):
                        if is_sup:
                            base_obj.sup_items.extend(run_items)
                        else:
                            base_obj.sub_items.extend(run_items)
                        base_obj.bbox = union_bboxes([base_obj.bbox] + [r.bbox for r in run_items])
                    else:
                        base_node = _item_to_math_node(
                            base_obj,
                            page_number=page_number,
                            body_font_size=body_font_size,
                            decisions_out=decisions_out,
                            region_id=region_id,
                            block_id=block_id,
                            has_set_context=has_set_context,
                        )
                        scripted[-1] = _ScriptAttachment(
                            base=base_node,
                            bbox=union_bboxes([base_obj.bbox] + [r.bbox for r in run_items]),
                            baseline_y=base_obj.baseline_y,
                            font_size=base_obj.font_size,
                            sub_items=[] if is_sup else run_items,
                            sup_items=run_items if is_sup else [],
                        )
                    decisions_out.append(
                        ExtractionDecision(
                            decision_id=f"{region_id}_scr_2d_{s_idx}",
                            candidate_type="script",
                            outcome=DecisionOutcome.ACCEPTED.value,
                            source_glyph_ids=tuple(gid for r in run_items for gid in r.glyph_ids),
                            source_bboxes=(union_bboxes([r.bbox for r in run_items]),),
                            evidence={
                                "script_mode": "2d_baseline_displacement",
                                "role": "superscript" if is_sup else "subscript",
                                "baseline_delta": round(tok.baseline_y - base_obj.baseline_y, 2),
                                "font_ratio": round(tok.font_size / max(1.0, base_obj.font_size), 2),
                            },
                            confidence=0.90,
                            constructed_node_type="ScriptNode",
                            validation_status="pending_builder",
                        )
                    )
                    s_idx = k
                    continue

            scripted.append(tok)
            s_idx += 1

        return scripted

    collapsed_seq = _collapse_delimiters_and_scripts(tokens)
    return _parse_collapsed_sequence(
        collapsed_seq,
        page_number=page_number,
        body_font_size=body_font_size,
        decisions_out=decisions_out,
        region_id=region_id,
        block_id=block_id,
        has_set_context=has_set_context,
    )


def _is_function_callee_candidate(obj: Any) -> bool:
    if isinstance(obj, _BracketedGroupItem):
        if isinstance(obj.node, (BinaryOpNode, SymbolNode)):
            return True
        return isinstance(obj.node, DelimitedNode) and obj.node.kind == DelimiterKind.PAREN.value and isinstance(
            obj.node.body, BinaryOpNode
        )
    if isinstance(obj, _ScriptAttachment):
        return True
    if isinstance(obj, _LayoutItem):
        if obj.kind == "word":
            return True
        if obj.kind == "glyph":
            sym_name, _ = decode_math_glyph(obj.text, obj.glyph.font_name if obj.glyph else "", 0)
            return len(sym_name) > 0 and sym_name.isalpha()
    return False


def _is_operator_like_collapsed(obj: Any) -> bool:
    if isinstance(obj, _LayoutItem) and obj.kind == "glyph":
        return obj.text in _RELATION_CHAR_MAP or obj.text in _BINARY_CHAR_MAP or obj.text == ","
    return False


def _item_to_math_node(
    obj: _LayoutItem | _BracketedGroupItem | _ScriptAttachment,
    *,
    page_number: int,
    body_font_size: float,
    decisions_out: list[ExtractionDecision],
    region_id: str,
    block_id: str | None,
    has_set_context: bool,
) -> MathNode:
    if isinstance(obj, _BracketedGroupItem):
        return obj.node
    if isinstance(obj, _ScriptAttachment):
        base_node = obj.base
        sub_node: MathNode | None = None
        sup_node: MathNode | None = None
        if obj.sub_items:
            sub_node = _parse_collapsed_sequence(
                obj.sub_items,
                page_number=page_number,
                body_font_size=body_font_size,
                decisions_out=decisions_out,
                region_id=f"{region_id}_sub",
                block_id=block_id,
                has_set_context=has_set_context,
            )
        if obj.sup_items:
            sup_node = _parse_collapsed_sequence(
                obj.sup_items,
                page_number=page_number,
                body_font_size=body_font_size,
                decisions_out=decisions_out,
                region_id=f"{region_id}_sup",
                block_id=block_id,
                has_set_context=has_set_context,
            )
        return ScriptNode(
            base=base_node,  # type: ignore[arg-type]
            subscript=sub_node,
            superscript=sup_node,
            provenance=_make_prov(page_number, obj.bbox, None, block_id),
        )
    if obj.node is not None:
        return obj.node
    if obj.glyph is not None:
        return _glyph_to_atom_node(obj.glyph, page_number)
    raise _StructureUncertaintyError(DecisionOutcome.UNSUPPORTED_STRUCTURE.value, "unconvertible_layout_item", "atom")


def _parse_collapsed_sequence(
    seq: Sequence[_LayoutItem | _BracketedGroupItem | _ScriptAttachment],
    *,
    page_number: int,
    body_font_size: float,
    decisions_out: list[ExtractionDecision],
    region_id: str,
    block_id: str | None,
    has_set_context: bool,
) -> MathNode:
    if not seq:
        raise _StructureUncertaintyError(DecisionOutcome.INSUFFICIENT_GEOMETRY.value, "empty_subexpression", "expr")

    # 1. Lowest precedence: Relation operators
    rel_positions = [
        idx
        for idx, tok in enumerate(seq)
        if isinstance(tok, _LayoutItem) and tok.kind == "glyph" and tok.text in _RELATION_CHAR_MAP
    ]
    if len(rel_positions) > 1:
        raise _StructureUncertaintyError(
            DecisionOutcome.AMBIGUOUS.value,
            "multiple_top_level_relations_on_single_line",
            "relation",
            {"relation_count": len(rel_positions)},
        )
    if len(rel_positions) == 1:
        r_idx = rel_positions[0]
        if r_idx == 0 or r_idx == len(seq) - 1:
            raise _StructureUncertaintyError(
                DecisionOutcome.INSUFFICIENT_GEOMETRY.value,
                "dangling_relation_operator",
                "relation",
            )
        rel_tok = seq[r_idx]
        assert isinstance(rel_tok, _LayoutItem)
        left_n = _parse_collapsed_sequence(
            seq[:r_idx],
            page_number=page_number,
            body_font_size=body_font_size,
            decisions_out=decisions_out,
            region_id=f"{region_id}_lhs",
            block_id=block_id,
            has_set_context=has_set_context,
        )
        right_n = _parse_collapsed_sequence(
            seq[r_idx + 1 :],
            page_number=page_number,
            body_font_size=body_font_size,
            decisions_out=decisions_out,
            region_id=f"{region_id}_rhs",
            block_id=block_id,
            has_set_context=has_set_context,
        )
        bb = union_bboxes([t.bbox for t in seq])
        return RelationNode(
            op=_RELATION_CHAR_MAP[rel_tok.text],
            left=left_n,
            right=right_n,
            provenance=_make_prov(page_number, bb, None, block_id),
        )

    # 2. Set union / intersect
    for idx in range(len(seq) - 1, -1, -1):
        tok = seq[idx]
        if isinstance(tok, _LayoutItem) and tok.kind == "glyph" and tok.text in ("∪", "∩"):
            if idx == 0 or idx == len(seq) - 1:
                raise _StructureUncertaintyError(DecisionOutcome.INSUFFICIENT_GEOMETRY.value, "dangling_set_op", "binary")
            left_n = _parse_collapsed_sequence(
                seq[:idx],
                page_number=page_number,
                body_font_size=body_font_size,
                decisions_out=decisions_out,
                region_id=f"{region_id}_ul",
                block_id=block_id,
                has_set_context=has_set_context,
            )
            right_n = _parse_collapsed_sequence(
                seq[idx + 1 :],
                page_number=page_number,
                body_font_size=body_font_size,
                decisions_out=decisions_out,
                region_id=f"{region_id}_ur",
                block_id=block_id,
                has_set_context=has_set_context,
            )
            return BinaryOpNode(
                op=_BINARY_CHAR_MAP[tok.text],
                left=left_n,
                right=right_n,
                provenance=_make_prov(page_number, union_bboxes([t.bbox for t in seq]), None, block_id),
            )

    # 3. Additive operators `+`, `-`, `−` (skip leading unary signs at idx == 0)
    for idx in range(len(seq) - 1, 0, -1):
        tok = seq[idx]
        if isinstance(tok, _LayoutItem) and tok.kind == "glyph" and tok.text in ("+", "-", "−"):
            prev_tok = seq[idx - 1]
            if isinstance(prev_tok, _LayoutItem) and prev_tok.kind == "glyph" and (
                prev_tok.text in _BINARY_CHAR_MAP or prev_tok.text in _RELATION_CHAR_MAP
            ):
                continue
            if idx == len(seq) - 1:
                raise _StructureUncertaintyError(DecisionOutcome.INSUFFICIENT_GEOMETRY.value, "dangling_additive_op", "binary")
            left_n = _parse_collapsed_sequence(
                seq[:idx],
                page_number=page_number,
                body_font_size=body_font_size,
                decisions_out=decisions_out,
                region_id=f"{region_id}_al",
                block_id=block_id,
                has_set_context=has_set_context,
            )
            right_n = _parse_collapsed_sequence(
                seq[idx + 1 :],
                page_number=page_number,
                body_font_size=body_font_size,
                decisions_out=decisions_out,
                region_id=f"{region_id}_ar",
                block_id=block_id,
                has_set_context=has_set_context,
            )
            return BinaryOpNode(
                op=_BINARY_CHAR_MAP[tok.text],
                left=left_n,
                right=right_n,
                provenance=_make_prov(page_number, union_bboxes([t.bbox for t in seq]), None, block_id),
            )

    # 4. Multiplicative & specialized binary operators (`∘`, `*`, `·`, `/`, `×`, `⊙`, `⊗`, `⊘`)
    for idx in range(len(seq) - 1, 0, -1):
        tok = seq[idx]
        if isinstance(tok, _LayoutItem) and tok.kind == "glyph" and tok.text in ("*", "·", "∙", "/", "∘", "⊙", "⊗", "⊘", "×"):
            if idx == len(seq) - 1:
                raise _StructureUncertaintyError(DecisionOutcome.INSUFFICIENT_GEOMETRY.value, "dangling_mult_op", "binary")
            left_n = _parse_collapsed_sequence(
                seq[:idx],
                page_number=page_number,
                body_font_size=body_font_size,
                decisions_out=decisions_out,
                region_id=f"{region_id}_ml",
                block_id=block_id,
                has_set_context=has_set_context,
            )
            right_n = _parse_collapsed_sequence(
                seq[idx + 1 :],
                page_number=page_number,
                body_font_size=body_font_size,
                decisions_out=decisions_out,
                region_id=f"{region_id}_mr",
                block_id=block_id,
                has_set_context=has_set_context,
            )
            return BinaryOpNode(
                op=_BINARY_CHAR_MAP[tok.text],
                left=left_n,
                right=right_n,
                provenance=_make_prov(page_number, union_bboxes([t.bbox for t in seq]), None, block_id),
            )

    # 5. Leading unary operator
    first = seq[0]
    if isinstance(first, _LayoutItem) and first.kind == "glyph" and first.text in _UNARY_CHAR_MAP and len(seq) >= 2:
        operand_n = _parse_collapsed_sequence(
            seq[1:],
            page_number=page_number,
            body_font_size=body_font_size,
            decisions_out=decisions_out,
            region_id=f"{region_id}_un",
            block_id=block_id,
            has_set_context=has_set_context,
        )
        return UnaryOpNode(
            op=_UNARY_CHAR_MAP[first.text],
            operand=operand_n,
            provenance=_make_prov(page_number, union_bboxes([t.bbox for t in seq]), None, block_id),
        )

    # 6. Implicit multiplication left-to-right across adjacent primary terms (`a x`, `c x`)
    if len(seq) == 1:
        return _item_to_math_node(
            seq[0],
            page_number=page_number,
            body_font_size=body_font_size,
            decisions_out=decisions_out,
            region_id=region_id,
            block_id=block_id,
            has_set_context=has_set_context,
        )

    acc = _item_to_math_node(
        seq[0],
        page_number=page_number,
        body_font_size=body_font_size,
        decisions_out=decisions_out,
        region_id=f"{region_id}_p0",
        block_id=block_id,
        has_set_context=has_set_context,
    )
    acc_bb = seq[0].bbox
    for idx, term in enumerate(seq[1:], start=1):
        rhs_node = _item_to_math_node(
            term,
            page_number=page_number,
            body_font_size=body_font_size,
            decisions_out=decisions_out,
            region_id=f"{region_id}_p{idx}",
            block_id=block_id,
            has_set_context=has_set_context,
        )
        acc_bb = union_bboxes([acc_bb, term.bbox])
        acc = BinaryOpNode(
            op=BinaryOp.IMPLICIT_MUL.value,
            left=acc,
            right=rhs_node,
            provenance=_make_prov(page_number, acc_bb, None, block_id),
        )
    return acc


def _build_node_from_geometry(
    glyphs: Sequence[GlyphBox],
    vector_lines: Sequence[VectorLine],
    *,
    page_number: int,
    body_font_size: float,
    page_width: float,
    decisions_out: list[ExtractionDecision],
    region_id: str,
    block_id: str | None,
    has_set_context: bool,
    structural_context_kind: str = "STANDALONE_INLINE",
    line_context_glyphs: Sequence[GlyphBox] = (),
    parent_baseline_context: BaselineContext | None = None,
) -> MathNode:
    """Resolve 2D matrices and fraction bars, then parse remaining ordered items into MathNode."""
    if not glyphs:
        raise _StructureUncertaintyError(
            DecisionOutcome.INSUFFICIENT_GEOMETRY.value,
            "empty_glyph_region",
            "expression",
        )

    # Stage 15 OD-2 M2 + UI-05 Layer 2: build read-only unique glyph_lookup before AST construction.
    try:
        glyph_lookup = build_glyph_lookup(glyphs)
    except SignedExponentError as exc:
        raise _StructureUncertaintyError(
            exc.outcome,
            exc.reason,
            exc.candidate_type,
            exc.evidence,
        ) from exc

    mat_cands, mat_decs = detect_matrix_candidates(
        glyphs, vector_lines, body_font_size, decision_prefix=f"{region_id}_mat"
    )
    decisions_out.extend(mat_decs)
    for dec in mat_decs:
        if dec.outcome in (DecisionOutcome.AMBIGUOUS.value, DecisionOutcome.REJECTED.value):
            raise _StructureUncertaintyError(
                dec.outcome,
                dec.uncertainty_reason or "ambiguous_matrix",
                "matrix",
                dec.evidence,
            )

    claimed_g: set[str] = set()
    claimed_l: set[str] = set()
    for mc in mat_cands:
        claimed_g.update(mc.consumed_glyph_ids)
        claimed_l.update(mc.consumed_line_ids)

    rem_glyphs_for_frac = [g for g in glyphs if g.glyph_id not in claimed_g]
    rem_lines_for_frac = [vl for vl in vector_lines if vl.line_id not in claimed_l]

    frac_cands, frac_decs = detect_fraction_candidates(
        rem_glyphs_for_frac, rem_lines_for_frac, body_font_size, page_width, decision_prefix=f"{region_id}_frac"
    )
    decisions_out.extend(frac_decs)
    for dec in frac_decs:
        if dec.outcome in (DecisionOutcome.AMBIGUOUS.value, DecisionOutcome.REJECTED.value):
            raise _StructureUncertaintyError(
                dec.outcome,
                dec.uncertainty_reason or "fraction_detection_failed",
                "fraction",
                dec.evidence,
            )

    for fc in frac_cands:
        claimed_g.update(fc.consumed_glyph_ids)
        claimed_l.update(fc.consumed_line_ids)

    # Option A parent baseline context for matrix cells and fraction numerator/denominator sub-slices.
    pre_parent_ctx = parent_baseline_context
    if mat_cands or frac_cands:
        outer_items = [
            _LayoutItem(
                kind="glyph",
                bbox=g.bbox,
                baseline_y=g.baseline_y,
                font_size=g.font_size,
                glyph=g,
                glyph_ids=(g.glyph_id,),
                text=g.text,
            )
            for g in sorted((g for g in glyphs if g.glyph_id not in claimed_g), key=lambda g: (g.bbox[0], g.bbox[1]))
        ]
        outer_items = _coalesce_adjacent_digits_and_ops(outer_items, page_number, body_font_size, block_id)
        pre_parent_ctx = resolve_baseline_context(
            outer_items,
            body_font_size=body_font_size,
            structural_context_kind=structural_context_kind,
            line_context_glyphs=line_context_glyphs,
            parent_baseline_context=parent_baseline_context,
            glyph_lookup=glyph_lookup,
        )

    box_items: list[_LayoutItem] = []

    for m_idx, mc in enumerate(mat_cands):
        m_node = _build_matrix_node_from_candidate(
            mc,
            page_number=page_number,
            body_font_size=body_font_size,
            page_width=page_width,
            decisions_out=decisions_out,
            region_id=f"{region_id}_m{m_idx}",
            block_id=block_id,
            has_set_context=has_set_context,
            parent_baseline_context=pre_parent_ctx,
        )
        box_items.append(
            _LayoutItem(
                kind="matrix",
                bbox=mc.bbox,
                baseline_y=0.5 * (mc.bbox[1] + mc.bbox[3]),
                font_size=body_font_size,
                glyph_ids=tuple(sorted(mc.consumed_glyph_ids)),
                text="mat(...)",
                node=m_node,
            )
        )

    for f_idx, fc in enumerate(frac_cands):
        f_node = _build_fraction_node_from_candidate(
            fc,
            page_number=page_number,
            body_font_size=body_font_size,
            page_width=page_width,
            decisions_out=decisions_out,
            region_id=f"{region_id}_f{f_idx}",
            block_id=block_id,
            has_set_context=has_set_context,
            parent_baseline_context=pre_parent_ctx,
        )
        box_items.append(
            _LayoutItem(
                kind="fraction",
                bbox=fc.bbox,
                baseline_y=fc.bar.cy,
                font_size=body_font_size,
                glyph_ids=tuple(sorted(fc.consumed_glyph_ids)),
                text="frac(...)",
                node=f_node,
            )
        )

    for g in glyphs:
        if g.glyph_id in claimed_g:
            continue
        box_items.append(
            _LayoutItem(
                kind="glyph",
                bbox=g.bbox,
                baseline_y=g.baseline_y,
                font_size=g.font_size,
                glyph=g,
                glyph_ids=(g.glyph_id,),
                text=g.text,
            )
        )

    box_items.sort(key=lambda item: (item.bbox[0], item.bbox[1]))

    # Stage 12 defense-in-depth: detect vertically disjoint cross-line items on linear non-fraction/matrix sequences
    if (not frac_cands) and (not mat_cands) and len(box_items) >= 3:
        main_items = [it for it in box_items if it.font_size >= 0.78 * body_font_size]
        if len(main_items) >= 2:
            local_base = float(statistics.median(it.baseline_y for it in main_items))
            local_fs = max(1.0, float(statistics.median(it.font_size for it in main_items)))
            near_main = [it for it in main_items if abs(it.baseline_y - local_base) <= 0.55 * local_fs]
            if near_main:
                min_y0 = min(it.bbox[1] for it in near_main)
                max_y1 = max(it.bbox[3] for it in near_main)
                for it in box_items:
                    disjoint_below = it.bbox[1] > max_y1 + 0.22 * local_fs and (it.baseline_y - local_base) > 0.85 * local_fs
                    disjoint_above = it.bbox[3] < min_y0 - 0.45 * local_fs and (local_base - it.baseline_y) > 0.95 * local_fs
                    if disjoint_below or disjoint_above:
                        raise _StructureUncertaintyError(
                            DecisionOutcome.AMBIGUOUS.value,
                            "cross_line_vertical_contamination",
                            "geometry_isolation",
                            {
                                "text": it.text,
                                "item_baseline_y": round(it.baseline_y, 2),
                                "local_baseline_y": round(local_base, 2),
                            },
                        )

    box_items = _coalesce_adjacent_digits_and_ops(box_items, page_number, body_font_size, block_id)
    baseline_context = resolve_baseline_context(
        box_items,
        body_font_size=body_font_size,
        structural_context_kind=structural_context_kind,
        line_context_glyphs=line_context_glyphs,
        parent_baseline_context=parent_baseline_context,
        glyph_lookup=glyph_lookup,
    )

    return _group_scripts_and_expressions(
        box_items,
        page_number=page_number,
        body_font_size=body_font_size,
        decisions_out=decisions_out,
        region_id=region_id,
        block_id=block_id,
        has_set_context=has_set_context,
        glyph_lookup=glyph_lookup,
        baseline_context=baseline_context,
    )


def build_expression_for_region(
    region: MathRegionCandidate,
    body_font_size: float,
    page_width: float,
) -> RegionExtractionResult:
    """Construct and validate a MathExpression (or report explicit uncertainty) for one region."""
    decisions: list[ExtractionDecision] = list(region.pre_decisions)
    for pre_dec in region.pre_decisions:
        if pre_dec.candidate_type in ("resource_guard", "mixed_font_inline", "semantic_boundary") and pre_dec.outcome in (
            DecisionOutcome.AMBIGUOUS.value,
            DecisionOutcome.UNSUPPORTED_STRUCTURE.value,
            DecisionOutcome.REJECTED.value,
        ):
            return RegionExtractionResult(
                region_id=region.region_id,
                page_number=region.page_number,
                column_index=region.column_index,
                bbox=region.bbox,
                source_text=region.source_text,
                outcome=pre_dec.outcome,
                expression=None,
                typst_output=None,
                validation_issues=(pre_dec.uncertainty_reason,) if pre_dec.uncertainty_reason else (),
                decisions=tuple(decisions),
                uncertainty_reason=pre_dec.uncertainty_reason,
                is_inline=region.is_inline,
            )
    if not any(d.candidate_type == "cmex_delimiter" for d in decisions):
        assembled_glyphs, cmex_decs = assemble_cmex_delimiters(
            region.glyphs,
            body_font_size,
            decision_prefix=f"{region.region_id}_cmex",
        )
        if cmex_decs:
            decisions.extend(cmex_decs)
            if assembled_glyphs != region.glyphs:
                region = replace(region, glyphs=assembled_glyphs)
    pre_gate = evaluate_region_pre_gate(region)
    if not pre_gate.passed:
        decisions.append(
            ExtractionDecision(
                decision_id=f"{region.region_id}_pre_gate",
                candidate_type=pre_gate.candidate_type,
                outcome=pre_gate.outcome or DecisionOutcome.UNSUPPORTED_STRUCTURE.value,
                source_glyph_ids=tuple(g.glyph_id for g in region.glyphs),
                source_bboxes=(region.bbox,),
                evidence=pre_gate.evidence,
                confidence=0.10,
                rejected_alternatives=("MathExpression",),
                validation_status="blocked_pre_gate",
                uncertainty_reason=pre_gate.reason,
            )
        )
        return RegionExtractionResult(
            region_id=region.region_id,
            page_number=region.page_number,
            column_index=region.column_index,
            bbox=region.bbox,
            source_text=region.source_text,
            outcome=pre_gate.outcome or DecisionOutcome.UNSUPPORTED_STRUCTURE.value,
            expression=None,
            typst_output=None,
            validation_issues=(),
            decisions=tuple(decisions),
            uncertainty_reason=pre_gate.reason,
            is_inline=region.is_inline,
        )

    has_set_context = any(g.text in _SET_CONTEXT_CHARS for g in region.glyphs)

    try:
        # Check for aligned multi-line equations before collapsing rows horizontally
        aligned_rows, align_decs = detect_aligned_equation_lines(
            region.glyphs, region.vector_lines, body_font_size, decision_prefix=f"{region.region_id}_al"
        )
        decisions.extend(align_decs)
        for dec in align_decs:
            if dec.outcome == DecisionOutcome.AMBIGUOUS.value:
                raise _StructureUncertaintyError(
                    DecisionOutcome.AMBIGUOUS.value,
                    dec.uncertainty_reason or "unaligned_multiline_relations",
                    "aligned_equations",
                    dec.evidence,
                )

        if aligned_rows is not None and not region.vector_lines:
            eq_lines: list[EquationLineNode] = []
            for r_idx, row_g in enumerate(aligned_rows):
                body_g, line_tag = _strip_trailing_equation_tag(row_g, body_font_size)
                row_bb = union_bboxes([g.bbox for g in row_g])
                row_node = _build_node_from_geometry(
                    body_g,
                    (),
                    page_number=region.page_number,
                    body_font_size=body_font_size,
                    page_width=page_width,
                    decisions_out=decisions,
                    region_id=f"{region.region_id}_row{r_idx}",
                    block_id=region.block_id,
                    has_set_context=has_set_context,
                )
                if not isinstance(row_node, RelationNode):
                    raise _StructureUncertaintyError(
                        DecisionOutcome.AMBIGUOUS.value,
                        "aligned_row_not_relation",
                        "aligned_equations",
                    )
                eq_lines.append(
                    EquationLineNode(
                        lhs=row_node.left,
                        relation=row_node.op,
                        rhs=row_node.right,
                        tag=line_tag,
                        provenance=_make_prov(region.page_number, row_bb, "".join(g.text for g in row_g), region.block_id),
                    )
                )
            root: MathNode = AlignedEquationsNode(
                lines=tuple(eq_lines),
                provenance=_make_prov(region.page_number, region.bbox, region.source_text, region.block_id),
            )
            eq_tag = None
        else:
            body_glyphs, eq_tag = _strip_trailing_equation_tag(region.glyphs, body_font_size)
            root = _build_node_from_geometry(
                body_glyphs,
                region.vector_lines,
                page_number=region.page_number,
                body_font_size=body_font_size,
                page_width=page_width,
                decisions_out=decisions,
                region_id=region.region_id,
                block_id=region.block_id,
                has_set_context=has_set_context,
                line_context_glyphs=region.line_context_glyphs,
            )

        expr = MathExpression(
            root=root,
            display_mode="inline" if region.is_inline else "display",
            equation_tag=eq_tag,
            provenance=_make_prov(region.page_number, region.bbox, region.source_text, region.block_id),
        )
        val_issues = tuple(validate_math_ir(expr, strict=False))
        if val_issues:
            decisions.append(
                ExtractionDecision(
                    decision_id=f"{region.region_id}_val",
                    candidate_type="region",
                    outcome=DecisionOutcome.REJECTED.value,
                    source_glyph_ids=tuple(g.glyph_id for g in region.glyphs),
                    source_bboxes=(region.bbox,),
                    evidence={"validation_issues": list(val_issues)},
                    confidence=0.10,
                    constructed_node_type=type(root).__name__,
                    validation_status="failed",
                    uncertainty_reason="; ".join(val_issues),
                )
            )
            return RegionExtractionResult(
                region_id=region.region_id,
                page_number=region.page_number,
                column_index=region.column_index,
                bbox=region.bbox,
                source_text=region.source_text,
                outcome=DecisionOutcome.REJECTED.value,
                expression=None,
                typst_output=None,
                validation_issues=val_issues,
                decisions=tuple(decisions),
                uncertainty_reason="; ".join(val_issues),
                is_inline=region.is_inline,
            )

        typst_out = math_ir_to_typst(expr, validate=False)
        post_gate = evaluate_expression_post_gate(region, expr, typst_out, body_font_size=body_font_size)
        if not post_gate.passed:
            decisions.append(
                ExtractionDecision(
                    decision_id=f"{region.region_id}_post_gate",
                    candidate_type=post_gate.candidate_type,
                    outcome=post_gate.outcome or DecisionOutcome.REJECTED.value,
                    source_glyph_ids=tuple(g.glyph_id for g in region.glyphs),
                    source_bboxes=(region.bbox,),
                    evidence=post_gate.evidence,
                    confidence=0.10,
                    constructed_node_type=type(root).__name__,
                    rejected_alternatives=("MathExpression",),
                    validation_status="blocked_post_gate",
                    uncertainty_reason=post_gate.reason,
                )
            )
            return RegionExtractionResult(
                region_id=region.region_id,
                page_number=region.page_number,
                column_index=region.column_index,
                bbox=region.bbox,
                source_text=region.source_text,
                outcome=post_gate.outcome or DecisionOutcome.REJECTED.value,
                expression=None,
                typst_output=None,
                validation_issues=(post_gate.reason,) if post_gate.reason else (),
                decisions=tuple(decisions),
                uncertainty_reason=post_gate.reason,
                is_inline=region.is_inline,
            )

        decisions.append(
            ExtractionDecision(
                decision_id=f"{region.region_id}_final",
                candidate_type="region",
                outcome=DecisionOutcome.ACCEPTED.value,
                source_glyph_ids=tuple(g.glyph_id for g in region.glyphs),
                source_bboxes=(region.bbox,),
                evidence={"is_inline": region.is_inline, "equation_tag": eq_tag},
                confidence=0.90,
                constructed_node_type=type(root).__name__,
                validation_status="passed",
            )
        )
        return RegionExtractionResult(
            region_id=region.region_id,
            page_number=region.page_number,
            column_index=region.column_index,
            bbox=region.bbox,
            source_text=region.source_text,
            outcome=DecisionOutcome.ACCEPTED.value,
            expression=expr,
            typst_output=typst_out,
            validation_issues=(),
            decisions=tuple(decisions),
            uncertainty_reason=None,
            is_inline=region.is_inline,
        )

    except _StructureUncertaintyError as exc:
        decisions.append(
            ExtractionDecision(
                decision_id=f"{region.region_id}_uncertain",
                candidate_type=exc.candidate_type,
                outcome=exc.outcome,
                source_glyph_ids=tuple(g.glyph_id for g in region.glyphs),
                source_bboxes=(region.bbox,),
                evidence=exc.evidence,
                confidence=0.20,
                rejected_alternatives=("MathExpression",),
                validation_status="skipped_uncertain",
                uncertainty_reason=exc.reason,
            )
        )
        return RegionExtractionResult(
            region_id=region.region_id,
            page_number=region.page_number,
            column_index=region.column_index,
            bbox=region.bbox,
            source_text=region.source_text,
            outcome=exc.outcome,
            expression=None,
            typst_output=None,
            validation_issues=(),
            decisions=tuple(decisions),
            uncertainty_reason=exc.reason,
            is_inline=region.is_inline,
        )


def extract_math_from_normalized_page(norm_page: NormalizedPageGeometry) -> PageExtractionResult:
    """Run spatial grouping and MathIR construction over a NormalizedPageGeometry."""
    meta = norm_page.metadata
    page_w = max(1.0, meta.page_rect[2] - meta.page_rect[0])
    regions = detect_math_regions(norm_page)
    results = tuple(
        build_expression_for_region(reg, meta.body_font_size, page_w)
        for reg in regions
    )
    all_decs = tuple(dec for res in results for dec in res.decisions)
    return PageExtractionResult(
        page_number=meta.page_number,
        metadata=meta,
        regions=results,
        all_decisions=all_decs,
    )


def extract_math_from_page(page: fitz.Page, page_number: int = 1) -> PageExtractionResult:
    """Extract normalized 2D geometry and MathIR expressions from a single PyMuPDF Page."""
    raw_glyphs, raw_lines, page_info = extract_raw_page_geometry(page, page_number=page_number)
    norm_page = normalize_page_geometry(
        raw_glyphs,
        raw_lines,
        page_number=page_number,
        rotation=page_info["rotation"],
        mediabox=page_info["mediabox"],
        cropbox=page_info["cropbox"],
        page_rect=page_info["page_rect"],
    )
    return extract_math_from_normalized_page(norm_page)


def extract_math_from_pdf(pdf_path: str | Path) -> list[PageExtractionResult]:
    """Extract MathIR page results from every page of a PDF file (read-only)."""
    results: list[PageExtractionResult] = []
    with fitz.open(str(pdf_path)) as doc:
        for idx, page in enumerate(doc, start=1):
            results.append(extract_math_from_page(page, page_number=idx))
    return results
