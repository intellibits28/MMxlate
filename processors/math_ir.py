"""Isolated Proof-of-Concept Mathematical Intermediate Representation (MathIR).

Research prototype designed to evaluate whether a strongly typed, source-provenance-aware
expression tree can represent mathematical semantics cleanly and avoid reconstruction bugs
that geometry-based heuristics struggle with.

Strict isolation guarantees:
- Uses Python stdlib only (no runtime coupling to PyMuPDF, Typst, SQLite, or production pipelines).
- Compatible with Python 3.10+.
- Does NOT replace ``processors.mathematics.reconstruct_block_to_typst_math``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Union


MATH_IR_SCHEMA_VERSION = "1.0"


class ConstructionOrigin(str, Enum):
    MANUAL_AST = "manual_ast"
    SYNTHETIC_FIXTURE = "synthetic_fixture"
    GEOMETRY_EXTRACTED = "geometry_extracted"
    VERIFIED_OVERRIDE = "verified_override"


class SymbolStyle(str, Enum):
    ITALIC = "italic"
    UPRIGHT = "upright"
    BOLD = "bold"
    BOLD_ITALIC = "bold_italic"
    CALLIGRAPHIC = "calligraphic"
    BLACKBOARD = "blackboard"


class UnaryOp(str, Enum):
    NEG = "neg"
    POS = "pos"
    PARTIAL = "partial"
    NABLA = "nabla"
    NOT = "not"


class BinaryOp(str, Enum):
    ADD = "add"
    SUB = "sub"
    MUL = "mul"
    IMPLICIT_MUL = "implicit_mul"
    DIV = "div"
    COMPOSE = "compose"
    HADAMARD = "hadamard"
    KRONECKER = "kronecker"
    HADAMARD_DIV = "hadamard_div"
    UNION = "union"
    INTERSECT = "intersect"
    DOT = "dot"
    CROSS = "cross"


class RelationOp(str, Enum):
    EQ = "eq"
    NE = "ne"
    LT = "lt"
    GT = "gt"
    LE = "le"
    GE = "ge"
    APPROX = "approx"
    EQUIV = "equiv"
    IN = "in"
    NOTIN = "notin"
    SUBSET = "subset"
    SUBSETEQ = "subseteq"
    TO = "to"
    IMPLIES = "implies"
    IFF = "iff"


class MatrixDelimiter(str, Enum):
    PAREN = "paren"
    BRACKET = "bracket"
    BRACE = "brace"
    BAR = "bar"
    DOUBLE_BAR = "double_bar"
    NONE = "none"


class DelimiterKind(str, Enum):
    PAREN = "paren"
    BRACKET = "bracket"
    BRACE = "brace"
    BAR = "bar"
    DOUBLE_BAR = "double_bar"
    ANGLE = "angle"


_VALID_ORIGINS = frozenset(item.value for item in ConstructionOrigin)
_VALID_SYMBOL_STYLES = frozenset(item.value for item in SymbolStyle)
_VALID_UNARY_OPS = frozenset(item.value for item in UnaryOp)
_VALID_BINARY_OPS = frozenset(item.value for item in BinaryOp)
_VALID_RELATION_OPS = frozenset(item.value for item in RelationOp)
_VALID_MATRIX_DELIMS = frozenset(item.value for item in MatrixDelimiter)
_VALID_DELIM_KINDS = frozenset(item.value for item in DelimiterKind)
_VALID_FRACTION_STYLES = frozenset(("display", "inline", "slashed"))
_VALID_DISPLAY_MODES = frozenset(("display", "inline"))


class MathIRValidationError(ValueError):
    """Raised when strict MathIR validation detects structural or metadata defects."""


@dataclass(frozen=True)
class SourceProvenance:
    """Source location and construction provenance attached to MathIR expressions/nodes."""

    source_page: int | None = None
    bbox: tuple[float, float, float, float] | None = None
    source_text: str | None = None
    block_id: str | None = None
    origin: str = ConstructionOrigin.MANUAL_AST.value


@dataclass(frozen=True)
class SymbolNode:
    """Symbolic identifier (scalar variable, bold vector, operator symbol, Greek letter)."""

    name: str
    style: str = SymbolStyle.ITALIC.value
    provenance: SourceProvenance | None = None


@dataclass(frozen=True)
class NumberNode:
    """Numeric literal (integer or decimal representation preserved verbatim)."""

    value: str
    provenance: SourceProvenance | None = None


@dataclass(frozen=True)
class UnaryOpNode:
    """Unary mathematical operator applied to a single operand."""

    op: str
    operand: MathNode
    provenance: SourceProvenance | None = None


@dataclass(frozen=True)
class BinaryOpNode:
    """Binary mathematical operator combining left and right operands."""

    op: str
    left: MathNode
    right: MathNode
    provenance: SourceProvenance | None = None


@dataclass(frozen=True)
class FractionNode:
    """Structured fraction explicitly separating numerator and denominator subtrees."""

    numerator: MathNode
    denominator: MathNode
    style: str = "display"
    provenance: SourceProvenance | None = None


@dataclass(frozen=True)
class ScriptNode:
    """Base expression with optional subscript and/or superscript subtrees."""

    base: MathNode
    subscript: MathNode | None = None
    superscript: MathNode | None = None
    provenance: SourceProvenance | None = None


@dataclass(frozen=True)
class DelimitedNode:
    """Explicitly delimited mathematical expression."""

    kind: str
    body: MathNode
    provenance: SourceProvenance | None = None


@dataclass(frozen=True)
class IntervalNode:
    """Mathematical interval explicitly tracking left/right endpoint closure."""

    lower: MathNode
    upper: MathNode
    left_closed: bool
    right_closed: bool
    provenance: SourceProvenance | None = None


@dataclass(frozen=True)
class FunctionAppNode:
    """Function or operator application preserving callee structure and argument tuple."""

    callee: MathNode
    args: tuple[MathNode, ...]
    delimiters: str = DelimiterKind.PAREN.value
    provenance: SourceProvenance | None = None


@dataclass(frozen=True)
class MatrixCellNode:
    """Single matrix cell; ``content is None`` explicitly represents an empty sparse cell."""

    content: MathNode | None = None
    provenance: SourceProvenance | None = None

    @property
    def is_empty(self) -> bool:
        return self.content is None


@dataclass(frozen=True)
class MatrixRowNode:
    """Ordered row of matrix cells."""

    cells: tuple[MatrixCellNode, ...]
    provenance: SourceProvenance | None = None


@dataclass(frozen=True)
class MatrixNode:
    """2D matrix of rows with explicit surrounding delimiter metadata."""

    rows: tuple[MatrixRowNode, ...]
    delim: str = MatrixDelimiter.PAREN.value
    provenance: SourceProvenance | None = None


@dataclass(frozen=True)
class RelationNode:
    """Relational predicate (=, !=, <=, in, subset, etc.) between two expressions."""

    op: str
    left: MathNode
    right: MathNode
    provenance: SourceProvenance | None = None


@dataclass(frozen=True)
class EquationLineNode:
    """Single aligned equation line separating LHS, relation operator, RHS, and optional tag."""

    lhs: MathNode
    relation: str
    rhs: MathNode
    tag: str | None = None
    provenance: SourceProvenance | None = None


@dataclass(frozen=True)
class AlignedEquationsNode:
    """Sequence of vertically aligned multi-line equations sharing a logical block."""

    lines: tuple[EquationLineNode, ...]
    provenance: SourceProvenance | None = None


MathNode = Union[
    SymbolNode,
    NumberNode,
    UnaryOpNode,
    BinaryOpNode,
    FractionNode,
    ScriptNode,
    DelimitedNode,
    IntervalNode,
    FunctionAppNode,
    MatrixCellNode,
    MatrixRowNode,
    MatrixNode,
    RelationNode,
    EquationLineNode,
    AlignedEquationsNode,
]


@dataclass(frozen=True)
class MathExpression:
    """Top-level versioned MathIR container wrapping a root AST node and provenance."""

    root: MathNode
    schema_version: str = MATH_IR_SCHEMA_VERSION
    display_mode: str = "display"
    equation_tag: str | None = None
    provenance: SourceProvenance | None = None


@dataclass(frozen=True)
class MathIREvaluationRecord:
    """Audit record separating AST validity, PDF extraction outcome, semantics, and Typst output."""

    case_id: str
    construction_origin: str
    tree_construction_success: bool
    source_extraction_success: bool | None
    semantic_correctness_represented: bool
    typst_rendering_success: bool
    typst_output: str
    existing_engine_typst: str | None = None
    qa_issues: tuple[str, ...] = ()
    notes: str = ""


def _validate_provenance(prov: SourceProvenance | None, path: str, issues: list[str]) -> None:
    if prov is None:
        return
    if not isinstance(prov, SourceProvenance):
        issues.append(f"{path}.provenance: expected SourceProvenance")
        return
    if prov.source_page is not None:
        if isinstance(prov.source_page, bool) or not isinstance(prov.source_page, int) or prov.source_page < 1:
            issues.append(f"{path}.provenance.source_page: must be integer >= 1")
    if prov.bbox is not None:
        if not isinstance(prov.bbox, (tuple, list)) or len(prov.bbox) != 4:
            issues.append(f"{path}.provenance.bbox: must have 4 coordinates")
        else:
            coords: list[float] = []
            valid_nums = True
            for coord in prov.bbox:
                if isinstance(coord, bool) or not isinstance(coord, (int, float)) or not math.isfinite(float(coord)):
                    valid_nums = False
                    break
                coords.append(float(coord))
            if not valid_nums:
                issues.append(f"{path}.provenance.bbox: coordinates must be finite numbers")
            elif coords[0] > coords[2] or coords[1] > coords[3]:
                issues.append(f"{path}.provenance.bbox: inverted bbox coordinates ({coords})")
    if prov.origin not in _VALID_ORIGINS:
        issues.append(f"{path}.provenance.origin: unsupported origin {prov.origin!r}")


def _validate_node(node: Any, path: str, issues: list[str]) -> None:
    if isinstance(node, SymbolNode):
        if not isinstance(node.name, str) or not node.name.strip():
            issues.append(f"{path}.name: empty_symbol_name")
        if node.style not in _VALID_SYMBOL_STYLES:
            issues.append(f"{path}.style: invalid symbol style {node.style!r}")
        _validate_provenance(node.provenance, path, issues)
        return

    if isinstance(node, NumberNode):
        if not isinstance(node.value, str) or not node.value.strip():
            issues.append(f"{path}.value: empty_number_literal")
        _validate_provenance(node.provenance, path, issues)
        return

    if isinstance(node, UnaryOpNode):
        if node.op not in _VALID_UNARY_OPS:
            issues.append(f"{path}.op: unsupported unary op {node.op!r}")
        _validate_node(node.operand, f"{path}.operand", issues)
        _validate_provenance(node.provenance, path, issues)
        return

    if isinstance(node, BinaryOpNode):
        if node.op not in _VALID_BINARY_OPS:
            issues.append(f"{path}.op: unsupported binary op {node.op!r}")
        _validate_node(node.left, f"{path}.left", issues)
        _validate_node(node.right, f"{path}.right", issues)
        _validate_provenance(node.provenance, path, issues)
        return

    if isinstance(node, FractionNode):
        if node.style not in _VALID_FRACTION_STYLES:
            issues.append(f"{path}.style: unsupported fraction style {node.style!r}")
        _validate_node(node.numerator, f"{path}.numerator", issues)
        _validate_node(node.denominator, f"{path}.denominator", issues)
        _validate_provenance(node.provenance, path, issues)
        return

    if isinstance(node, ScriptNode):
        if node.subscript is None and node.superscript is None:
            issues.append(f"{path}: incomplete_script_missing_sub_and_super")
        _validate_node(node.base, f"{path}.base", issues)
        if node.subscript is not None:
            _validate_node(node.subscript, f"{path}.subscript", issues)
        if node.superscript is not None:
            _validate_node(node.superscript, f"{path}.superscript", issues)
        _validate_provenance(node.provenance, path, issues)
        return

    if isinstance(node, DelimitedNode):
        if node.kind not in _VALID_DELIM_KINDS:
            issues.append(f"{path}.kind: unsupported delimiter kind {node.kind!r}")
        _validate_node(node.body, f"{path}.body", issues)
        _validate_provenance(node.provenance, path, issues)
        return

    if isinstance(node, IntervalNode):
        if not isinstance(node.left_closed, bool) or not isinstance(node.right_closed, bool):
            issues.append(f"{path}: interval endpoint flags must be booleans")
        _validate_node(node.lower, f"{path}.lower", issues)
        _validate_node(node.upper, f"{path}.upper", issues)
        _validate_provenance(node.provenance, path, issues)
        return

    if isinstance(node, FunctionAppNode):
        if node.delimiters not in _VALID_DELIM_KINDS:
            issues.append(f"{path}.delimiters: unsupported delimiter kind {node.delimiters!r}")
        _validate_node(node.callee, f"{path}.callee", issues)
        if not isinstance(node.args, tuple):
            issues.append(f"{path}.args: must be tuple")
        else:
            for idx, arg in enumerate(node.args):
                _validate_node(arg, f"{path}.args[{idx}]", issues)
        _validate_provenance(node.provenance, path, issues)
        return

    if isinstance(node, MatrixCellNode):
        if node.content is not None:
            _validate_node(node.content, f"{path}.content", issues)
        _validate_provenance(node.provenance, path, issues)
        return

    if isinstance(node, MatrixRowNode):
        if not node.cells:
            issues.append(f"{path}: empty_matrix_row")
        for idx, cell in enumerate(node.cells):
            if not isinstance(cell, MatrixCellNode):
                issues.append(f"{path}.cells[{idx}]: expected MatrixCellNode")
            else:
                _validate_node(cell, f"{path}.cells[{idx}]", issues)
        _validate_provenance(node.provenance, path, issues)
        return

    if isinstance(node, MatrixNode):
        if node.delim not in _VALID_MATRIX_DELIMS:
            issues.append(f"{path}.delim: unsupported matrix delimiter {node.delim!r}")
        if not node.rows:
            issues.append(f"{path}: empty_matrix")
        else:
            widths: set[int] = set()
            for r_idx, row in enumerate(node.rows):
                if not isinstance(row, MatrixRowNode):
                    issues.append(f"{path}.rows[{r_idx}]: expected MatrixRowNode")
                else:
                    widths.add(len(row.cells))
                    _validate_node(row, f"{path}.rows[{r_idx}]", issues)
            if len(widths) > 1:
                issues.append(f"{path}: jagged_matrix_rows widths={sorted(widths)}")
        _validate_provenance(node.provenance, path, issues)
        return

    if isinstance(node, RelationNode):
        if node.op not in _VALID_RELATION_OPS:
            issues.append(f"{path}.op: unsupported relation op {node.op!r}")
        _validate_node(node.left, f"{path}.left", issues)
        _validate_node(node.right, f"{path}.right", issues)
        _validate_provenance(node.provenance, path, issues)
        return

    if isinstance(node, EquationLineNode):
        if node.relation not in _VALID_RELATION_OPS:
            issues.append(f"{path}.relation: unsupported relation op {node.relation!r}")
        _validate_node(node.lhs, f"{path}.lhs", issues)
        _validate_node(node.rhs, f"{path}.rhs", issues)
        _validate_provenance(node.provenance, path, issues)
        return

    if isinstance(node, AlignedEquationsNode):
        if not node.lines:
            issues.append(f"{path}: empty_aligned_equations")
        for idx, line in enumerate(node.lines):
            if not isinstance(line, EquationLineNode):
                issues.append(f"{path}.lines[{idx}]: expected EquationLineNode")
            else:
                _validate_node(line, f"{path}.lines[{idx}]", issues)
        _validate_provenance(node.provenance, path, issues)
        return

    issues.append(f"{path}: unknown MathNode type {type(node).__name__}")


def validate_math_ir(obj: MathExpression | MathNode, *, strict: bool = False) -> list[str]:
    """Validate structural, enum, matrix-dimension, and provenance invariants on MathIR."""
    issues: list[str] = []
    if isinstance(obj, MathExpression):
        if obj.schema_version != MATH_IR_SCHEMA_VERSION:
            issues.append(f"schema_version: expected {MATH_IR_SCHEMA_VERSION!r}, got {obj.schema_version!r}")
        if obj.display_mode not in _VALID_DISPLAY_MODES:
            issues.append(f"display_mode: expected 'display' or 'inline', got {obj.display_mode!r}")
        _validate_node(obj.root, "root", issues)
        _validate_provenance(obj.provenance, "expression", issues)
    else:
        _validate_node(obj, "node", issues)

    if strict and issues:
        raise MathIRValidationError("; ".join(issues))
    return issues


def _provenance_to_dict(prov: SourceProvenance | None) -> dict[str, Any] | None:
    if prov is None:
        return None
    return {
        "source_page": prov.source_page,
        "bbox": list(prov.bbox) if prov.bbox is not None else None,
        "source_text": prov.source_text,
        "block_id": prov.block_id,
        "origin": prov.origin,
    }


def _provenance_from_dict(raw: Any) -> SourceProvenance | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("provenance must be a mapping or null")
    bbox_raw = raw.get("bbox")
    bbox: tuple[float, float, float, float] | None = None
    if bbox_raw is not None:
        if not isinstance(bbox_raw, (list, tuple)) or len(bbox_raw) != 4:
            raise ValueError("provenance.bbox must contain 4 numbers")
        bbox = (float(bbox_raw[0]), float(bbox_raw[1]), float(bbox_raw[2]), float(bbox_raw[3]))
    source_page = raw.get("source_page")
    if source_page is not None:
        source_page = int(source_page)
    return SourceProvenance(
        source_page=source_page,
        bbox=bbox,
        source_text=raw.get("source_text"),
        block_id=raw.get("block_id"),
        origin=str(raw.get("origin") or ConstructionOrigin.MANUAL_AST.value),
    )


def math_ir_to_dict(obj: MathExpression | MathNode) -> dict[str, Any]:
    """Serialize a MathExpression or MathNode into a schema-tagged dictionary."""
    if isinstance(obj, MathExpression):
        return {
            "node_type": "MathExpression",
            "schema_version": obj.schema_version,
            "display_mode": obj.display_mode,
            "equation_tag": obj.equation_tag,
            "root": math_ir_to_dict(obj.root),
            "provenance": _provenance_to_dict(obj.provenance),
        }

    prov = _provenance_to_dict(obj.provenance)

    if isinstance(obj, SymbolNode):
        return {"node_type": "SymbolNode", "name": obj.name, "style": obj.style, "provenance": prov}
    if isinstance(obj, NumberNode):
        return {"node_type": "NumberNode", "value": obj.value, "provenance": prov}
    if isinstance(obj, UnaryOpNode):
        return {
            "node_type": "UnaryOpNode",
            "op": obj.op,
            "operand": math_ir_to_dict(obj.operand),
            "provenance": prov,
        }
    if isinstance(obj, BinaryOpNode):
        return {
            "node_type": "BinaryOpNode",
            "op": obj.op,
            "left": math_ir_to_dict(obj.left),
            "right": math_ir_to_dict(obj.right),
            "provenance": prov,
        }
    if isinstance(obj, FractionNode):
        return {
            "node_type": "FractionNode",
            "numerator": math_ir_to_dict(obj.numerator),
            "denominator": math_ir_to_dict(obj.denominator),
            "style": obj.style,
            "provenance": prov,
        }
    if isinstance(obj, ScriptNode):
        return {
            "node_type": "ScriptNode",
            "base": math_ir_to_dict(obj.base),
            "subscript": math_ir_to_dict(obj.subscript) if obj.subscript is not None else None,
            "superscript": math_ir_to_dict(obj.superscript) if obj.superscript is not None else None,
            "provenance": prov,
        }
    if isinstance(obj, DelimitedNode):
        return {
            "node_type": "DelimitedNode",
            "kind": obj.kind,
            "body": math_ir_to_dict(obj.body),
            "provenance": prov,
        }
    if isinstance(obj, IntervalNode):
        return {
            "node_type": "IntervalNode",
            "lower": math_ir_to_dict(obj.lower),
            "upper": math_ir_to_dict(obj.upper),
            "left_closed": obj.left_closed,
            "right_closed": obj.right_closed,
            "provenance": prov,
        }
    if isinstance(obj, FunctionAppNode):
        return {
            "node_type": "FunctionAppNode",
            "callee": math_ir_to_dict(obj.callee),
            "args": [math_ir_to_dict(a) for a in obj.args],
            "delimiters": obj.delimiters,
            "provenance": prov,
        }
    if isinstance(obj, MatrixCellNode):
        return {
            "node_type": "MatrixCellNode",
            "content": math_ir_to_dict(obj.content) if obj.content is not None else None,
            "provenance": prov,
        }
    if isinstance(obj, MatrixRowNode):
        return {
            "node_type": "MatrixRowNode",
            "cells": [math_ir_to_dict(c) for c in obj.cells],
            "provenance": prov,
        }
    if isinstance(obj, MatrixNode):
        return {
            "node_type": "MatrixNode",
            "rows": [math_ir_to_dict(r) for r in obj.rows],
            "delim": obj.delim,
            "provenance": prov,
        }
    if isinstance(obj, RelationNode):
        return {
            "node_type": "RelationNode",
            "op": obj.op,
            "left": math_ir_to_dict(obj.left),
            "right": math_ir_to_dict(obj.right),
            "provenance": prov,
        }
    if isinstance(obj, EquationLineNode):
        return {
            "node_type": "EquationLineNode",
            "lhs": math_ir_to_dict(obj.lhs),
            "relation": obj.relation,
            "rhs": math_ir_to_dict(obj.rhs),
            "tag": obj.tag,
            "provenance": prov,
        }
    if isinstance(obj, AlignedEquationsNode):
        return {
            "node_type": "AlignedEquationsNode",
            "lines": [math_ir_to_dict(ln) for ln in obj.lines],
            "provenance": prov,
        }

    raise TypeError(f"Unsupported MathIR object: {type(obj).__name__}")


def _node_from_dict(data: Mapping[str, Any]) -> MathNode:
    if not isinstance(data, Mapping):
        raise ValueError("MathIR node payload must be a mapping")
    node_type = data.get("node_type")
    prov = _provenance_from_dict(data.get("provenance"))

    if node_type == "SymbolNode":
        return SymbolNode(name=str(data["name"]), style=str(data.get("style", SymbolStyle.ITALIC.value)), provenance=prov)
    if node_type == "NumberNode":
        return NumberNode(value=str(data["value"]), provenance=prov)
    if node_type == "UnaryOpNode":
        return UnaryOpNode(op=str(data["op"]), operand=_node_from_dict(data["operand"]), provenance=prov)
    if node_type == "BinaryOpNode":
        return BinaryOpNode(
            op=str(data["op"]),
            left=_node_from_dict(data["left"]),
            right=_node_from_dict(data["right"]),
            provenance=prov,
        )
    if node_type == "FractionNode":
        return FractionNode(
            numerator=_node_from_dict(data["numerator"]),
            denominator=_node_from_dict(data["denominator"]),
            style=str(data.get("style", "display")),
            provenance=prov,
        )
    if node_type == "ScriptNode":
        sub = data.get("subscript")
        sup = data.get("superscript")
        return ScriptNode(
            base=_node_from_dict(data["base"]),
            subscript=_node_from_dict(sub) if sub is not None else None,
            superscript=_node_from_dict(sup) if sup is not None else None,
            provenance=prov,
        )
    if node_type == "DelimitedNode":
        return DelimitedNode(kind=str(data["kind"]), body=_node_from_dict(data["body"]), provenance=prov)
    if node_type == "IntervalNode":
        return IntervalNode(
            lower=_node_from_dict(data["lower"]),
            upper=_node_from_dict(data["upper"]),
            left_closed=bool(data["left_closed"]),
            right_closed=bool(data["right_closed"]),
            provenance=prov,
        )
    if node_type == "FunctionAppNode":
        return FunctionAppNode(
            callee=_node_from_dict(data["callee"]),
            args=tuple(_node_from_dict(a) for a in data["args"]),
            delimiters=str(data.get("delimiters", DelimiterKind.PAREN.value)),
            provenance=prov,
        )
    if node_type == "MatrixCellNode":
        content = data.get("content")
        return MatrixCellNode(
            content=_node_from_dict(content) if content is not None else None,
            provenance=prov,
        )
    if node_type == "MatrixRowNode":
        cells = tuple(_node_from_dict(c) for c in data["cells"])
        return MatrixRowNode(cells=cells, provenance=prov)  # type: ignore[arg-type]
    if node_type == "MatrixNode":
        rows = tuple(_node_from_dict(r) for r in data["rows"])
        return MatrixNode(
            rows=rows,  # type: ignore[arg-type]
            delim=str(data.get("delim", MatrixDelimiter.PAREN.value)),
            provenance=prov,
        )
    if node_type == "RelationNode":
        return RelationNode(
            op=str(data["op"]),
            left=_node_from_dict(data["left"]),
            right=_node_from_dict(data["right"]),
            provenance=prov,
        )
    if node_type == "EquationLineNode":
        return EquationLineNode(
            lhs=_node_from_dict(data["lhs"]),
            relation=str(data["relation"]),
            rhs=_node_from_dict(data["rhs"]),
            tag=data.get("tag"),
            provenance=prov,
        )
    if node_type == "AlignedEquationsNode":
        lines = tuple(_node_from_dict(ln) for ln in data["lines"])
        return AlignedEquationsNode(lines=lines, provenance=prov)  # type: ignore[arg-type]

    raise ValueError(f"Unknown MathIR node_type: {node_type!r}")


def math_ir_from_dict(data: Mapping[str, Any]) -> MathExpression | MathNode:
    """Reconstruct a MathExpression or MathNode from a serialized dictionary."""
    if not isinstance(data, Mapping):
        raise ValueError("MathIR payload must be a mapping")
    node_type = data.get("node_type")
    if node_type == "MathExpression":
        schema_version = str(data.get("schema_version") or "")
        if schema_version != MATH_IR_SCHEMA_VERSION:
            raise ValueError(f"Unsupported MathIR schema_version: {schema_version!r}")
        expr = MathExpression(
            root=_node_from_dict(data["root"]),
            schema_version=schema_version,
            display_mode=str(data.get("display_mode", "display")),
            equation_tag=data.get("equation_tag"),
            provenance=_provenance_from_dict(data.get("provenance")),
        )
        validate_math_ir(expr, strict=True)
        return expr
    node = _node_from_dict(data)
    validate_math_ir(node, strict=True)
    return node


def math_ir_to_json(obj: MathExpression | MathNode) -> str:
    """Serialize a MathIR object to canonical sorted JSON."""
    payload = math_ir_to_dict(obj)
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def math_ir_from_json(raw: str) -> MathExpression | MathNode:
    """Deserialize and strictly validate a canonical MathIR JSON string."""
    parsed = json.loads(raw)
    return math_ir_from_dict(parsed)


def compute_math_ir_hash(obj: MathExpression | MathNode) -> str:
    """Compute a deterministic SHA-256 hash over the canonical serialized MathIR tree."""
    return hashlib.sha256(math_ir_to_json(obj).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Isolated Typst Math Renderer (pure presentation projection from MathIR AST)
# ---------------------------------------------------------------------------

_KNOWN_TYPST_MATH_IDENTS = frozenset(
    {
        "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta",
        "iota", "kappa", "lambda", "mu", "nu", "xi", "omicron", "pi", "rho",
        "sigma", "tau", "upsilon", "phi", "chi", "psi", "omega",
        "Gamma", "Delta", "Theta", "Lambda", "Xi", "Pi", "Sigma", "Upsilon",
        "Phi", "Psi", "Omega",
        "partial", "nabla", "infinity", "ell", "hbar", "Re", "Im",
    }
)
_BARE_ALNUM_RE = re.compile(r"^[0-9]+$")
_SINGLE_ALPHA_RE = re.compile(r"^[A-Za-z\u0370-\u03ff\u1d00-\u1dbf\u2100-\u214f]$")

_UNARY_OP_TO_TYPST = {
    UnaryOp.NEG.value: "-",
    UnaryOp.POS.value: "+",
    UnaryOp.PARTIAL.value: "partial ",
    UnaryOp.NABLA.value: "nabla ",
    UnaryOp.NOT.value: "not ",
}

_BINARY_OP_PRECEDENCE = {
    BinaryOp.UNION.value: 1,
    BinaryOp.INTERSECT.value: 1,
    BinaryOp.ADD.value: 2,
    BinaryOp.SUB.value: 2,
    BinaryOp.MUL.value: 3,
    BinaryOp.IMPLICIT_MUL.value: 3,
    BinaryOp.DIV.value: 3,
    BinaryOp.HADAMARD.value: 3,
    BinaryOp.KRONECKER.value: 3,
    BinaryOp.HADAMARD_DIV.value: 3,
    BinaryOp.DOT.value: 3,
    BinaryOp.CROSS.value: 3,
    BinaryOp.COMPOSE.value: 4,
}

_BINARY_OP_TO_TYPST = {
    BinaryOp.ADD.value: " + ",
    BinaryOp.SUB.value: " - ",
    BinaryOp.MUL.value: " dot.op ",
    BinaryOp.IMPLICIT_MUL.value: " ",
    BinaryOp.DIV.value: " / ",
    BinaryOp.COMPOSE.value: " circle.small ",
    BinaryOp.HADAMARD.value: " dot.o ",
    BinaryOp.KRONECKER.value: " times.o ",
    BinaryOp.HADAMARD_DIV.value: " ⊘ ",
    BinaryOp.UNION.value: " union ",
    BinaryOp.INTERSECT.value: " inter ",
    BinaryOp.DOT.value: " dot.op ",
    BinaryOp.CROSS.value: " times ",
}

_RELATION_OP_TO_TYPST = {
    RelationOp.EQ.value: "=",
    RelationOp.NE.value: "!=",
    RelationOp.LT.value: "<",
    RelationOp.GT.value: ">",
    RelationOp.LE.value: "<=",
    RelationOp.GE.value: ">=",
    RelationOp.APPROX.value: "approx",
    RelationOp.EQUIV.value: "equiv",
    RelationOp.IN.value: "in",
    RelationOp.NOTIN.value: "in.not",
    RelationOp.SUBSET.value: "subset",
    RelationOp.SUBSETEQ.value: "subset.eq",
    RelationOp.TO.value: "->",
    RelationOp.IMPLIES.value: "==>",
    RelationOp.IFF.value: "<==>",
}

_MATRIX_DELIM_TO_TYPST = {
    MatrixDelimiter.PAREN.value: None,
    MatrixDelimiter.BRACKET.value: '"["',
    MatrixDelimiter.BRACE.value: '"{"',
    MatrixDelimiter.BAR.value: '"|"',
    MatrixDelimiter.DOUBLE_BAR.value: '"||"',
    MatrixDelimiter.NONE.value: "#none",
}


def _escape_typst_quoted(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


def _is_bare_typst_atom(node: MathNode) -> bool:
    if isinstance(node, NumberNode):
        return bool(_BARE_ALNUM_RE.fullmatch(node.value))
    if isinstance(node, SymbolNode) and node.style == SymbolStyle.ITALIC.value:
        return bool(_SINGLE_ALPHA_RE.fullmatch(node.name) or node.name in _KNOWN_TYPST_MATH_IDENTS)
    return False


def _render_symbol_typst(node: SymbolNode) -> str:
    name = node.name
    is_ident = bool(_SINGLE_ALPHA_RE.fullmatch(name) or name in _KNOWN_TYPST_MATH_IDENTS)
    inner = name if is_ident else f'"{_escape_typst_quoted(name)}"'
    style = node.style
    if style == SymbolStyle.ITALIC.value:
        return name if is_ident else f"italic({inner})"
    if style == SymbolStyle.UPRIGHT.value:
        if len(name) > 1 and name not in _KNOWN_TYPST_MATH_IDENTS:
            return f'op("{_escape_typst_quoted(name)}")'
        return f"upright({inner})"
    if style == SymbolStyle.BOLD.value:
        return f"bold({inner})"
    if style == SymbolStyle.BOLD_ITALIC.value:
        return f"bold(italic({inner}))"
    if style == SymbolStyle.CALLIGRAPHIC.value:
        return f"cal({inner})"
    if style == SymbolStyle.BLACKBOARD.value:
        return f"bb({inner})"
    raise ValueError(f"Unsupported SymbolStyle: {style!r}")


def _render_delimited_text(kind: str, body_txt: str) -> str:
    if kind == DelimiterKind.PAREN.value:
        return f"({body_txt})"
    if kind == DelimiterKind.BRACKET.value:
        return f"[{body_txt}]"
    if kind == DelimiterKind.BRACE.value:
        return "\\{" + body_txt + "\\}"
    if kind == DelimiterKind.BAR.value:
        return f"abs({body_txt})"
    if kind == DelimiterKind.DOUBLE_BAR.value:
        return f"norm({body_txt})"
    if kind == DelimiterKind.ANGLE.value:
        return f"lr(chevron.l {body_txt} chevron.r)"
    raise ValueError(f"Unsupported DelimiterKind: {kind!r}")


def _render_node_typst(node: MathNode) -> str:
    if isinstance(node, SymbolNode):
        return _render_symbol_typst(node)

    if isinstance(node, NumberNode):
        return node.value

    if isinstance(node, UnaryOpNode):
        prefix = _UNARY_OP_TO_TYPST[node.op]
        inner = _render_node_typst(node.operand)
        if isinstance(node.operand, (BinaryOpNode, RelationNode)):
            inner = f"({inner})"
        return f"{prefix}{inner}"

    if isinstance(node, BinaryOpNode):
        prec = _BINARY_OP_PRECEDENCE[node.op]
        left_txt = _render_node_typst(node.left)
        right_txt = _render_node_typst(node.right)
        if isinstance(node.left, BinaryOpNode) and _BINARY_OP_PRECEDENCE[node.left.op] < prec:
            left_txt = f"({left_txt})"
        if isinstance(node.right, BinaryOpNode):
            r_prec = _BINARY_OP_PRECEDENCE[node.right.op]
            if r_prec < prec or (node.op in (BinaryOp.SUB.value, BinaryOp.DIV.value) and r_prec == prec):
                right_txt = f"({right_txt})"
        elif isinstance(node.right, UnaryOpNode) and node.op in (BinaryOp.SUB.value, BinaryOp.DIV.value):
            right_txt = f"({right_txt})"
        return f"{left_txt}{_BINARY_OP_TO_TYPST[node.op]}{right_txt}"

    if isinstance(node, FractionNode):
        num_txt = _render_node_typst(node.numerator)
        den_txt = _render_node_typst(node.denominator)
        if node.style == "display":
            return f"frac({num_txt}, {den_txt})"
        if isinstance(node.numerator, (BinaryOpNode, RelationNode, FractionNode)):
            num_txt = f"({num_txt})"
        if isinstance(node.denominator, (BinaryOpNode, RelationNode, FractionNode)):
            den_txt = f"({den_txt})"
        return f"{num_txt} / {den_txt}"

    if isinstance(node, ScriptNode):
        base_txt = _render_node_typst(node.base)
        if isinstance(node.base, (BinaryOpNode, UnaryOpNode, FractionNode, RelationNode, ScriptNode, IntervalNode)):
            base_txt = f"({base_txt})"
        out = base_txt
        if node.subscript is not None:
            sub_txt = _render_node_typst(node.subscript)
            if not _is_bare_typst_atom(node.subscript):
                sub_txt = f"({sub_txt})"
            out = f"{out}_{sub_txt}"
        if node.superscript is not None:
            sup_txt = _render_node_typst(node.superscript)
            if not _is_bare_typst_atom(node.superscript):
                sup_txt = f"({sup_txt})"
            out = f"{out}^{sup_txt}"
        return out

    if isinstance(node, DelimitedNode):
        return _render_delimited_text(node.kind, _render_node_typst(node.body))

    if isinstance(node, IntervalNode):
        left_d = "[" if node.left_closed else "("
        right_d = "]" if node.right_closed else ")"
        return f"{left_d}{_render_node_typst(node.lower)}, {_render_node_typst(node.upper)}{right_d}"

    if isinstance(node, FunctionAppNode):
        callee_txt = _render_node_typst(node.callee)
        if isinstance(node.callee, (BinaryOpNode, UnaryOpNode, RelationNode, FractionNode)):
            callee_txt = f"({callee_txt})"
        args_txt = ", ".join(_render_node_typst(arg) for arg in node.args)
        if node.delimiters == DelimiterKind.PAREN.value:
            return f"{callee_txt}({args_txt})"
        return f"{callee_txt}{_render_delimited_text(node.delimiters, args_txt)}"

    if isinstance(node, MatrixCellNode):
        return "" if node.content is None else _render_node_typst(node.content)

    if isinstance(node, MatrixRowNode):
        return ", ".join(_render_node_typst(cell) for cell in node.cells)

    if isinstance(node, MatrixNode):
        delim_arg = _MATRIX_DELIM_TO_TYPST[node.delim]
        rows_txt = "; ".join(_render_node_typst(row) for row in node.rows)
        if delim_arg is None:
            return f"mat({rows_txt})"
        return f"mat(delim: {delim_arg}, {rows_txt})"

    if isinstance(node, RelationNode):
        rel = _RELATION_OP_TO_TYPST[node.op]
        return f"{_render_node_typst(node.left)} {rel} {_render_node_typst(node.right)}"

    if isinstance(node, EquationLineNode):
        rel = _RELATION_OP_TO_TYPST[node.relation]
        line_txt = f"{_render_node_typst(node.lhs)} &{rel} {_render_node_typst(node.rhs)}"
        if node.tag:
            line_txt = f"{line_txt} quad ({node.tag})"
        return line_txt

    if isinstance(node, AlignedEquationsNode):
        sep = " \\\n"
        return sep.join(_render_node_typst(line) for line in node.lines)

    raise TypeError(f"Unsupported MathNode for Typst rendering: {type(node).__name__}")


def math_ir_to_typst(obj: MathExpression | MathNode, *, validate: bool = True) -> str:
    """Render a MathExpression or MathNode to Typst math markup (without outer `$` fences)."""
    if validate:
        validate_math_ir(obj, strict=True)
    if isinstance(obj, MathExpression):
        rendered = _render_node_typst(obj.root)
        if obj.equation_tag:
            rendered = f"{rendered} quad ({obj.equation_tag})"
        return rendered
    return _render_node_typst(obj)


def math_ir_to_typst_snippet(expr: MathExpression, *, validate: bool = True) -> str:
    """Render a MathExpression wrapped in Typst `$ ... $` (display) or `$...$` (inline) fences."""
    body = math_ir_to_typst(expr, validate=validate)
    if expr.display_mode == "inline":
        return f"${body}$"
    return f"$ {body} $"


__all__ = [
    "MATH_IR_SCHEMA_VERSION",
    "ConstructionOrigin",
    "SymbolStyle",
    "UnaryOp",
    "BinaryOp",
    "RelationOp",
    "MatrixDelimiter",
    "DelimiterKind",
    "MathIRValidationError",
    "SourceProvenance",
    "SymbolNode",
    "NumberNode",
    "UnaryOpNode",
    "BinaryOpNode",
    "FractionNode",
    "ScriptNode",
    "DelimitedNode",
    "IntervalNode",
    "FunctionAppNode",
    "MatrixCellNode",
    "MatrixRowNode",
    "MatrixNode",
    "RelationNode",
    "EquationLineNode",
    "AlignedEquationsNode",
    "MathNode",
    "MathExpression",
    "MathIREvaluationRecord",
    "validate_math_ir",
    "math_ir_to_dict",
    "math_ir_from_dict",
    "math_ir_to_json",
    "math_ir_from_json",
    "compute_math_ir_hash",
    "math_ir_to_typst",
    "math_ir_to_typst_snippet",
]
