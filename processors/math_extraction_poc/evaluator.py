"""Isolated Stage 8 evaluation harness comparing the PoC against the Stage 4 production engine."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
import tracemalloc
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from parsers.pdf import PDFParser
from processors.math_ir import (
    AlignedEquationsNode,
    BinaryOp,
    BinaryOpNode,
    DelimitedNode,
    DelimiterKind,
    EquationLineNode,
    FractionNode,
    FunctionAppNode,
    IntervalNode,
    MathExpression,
    MathNode,
    MatrixCellNode,
    MatrixDelimiter,
    MatrixNode,
    MatrixRowNode,
    NumberNode,
    RelationNode,
    RelationOp,
    ScriptNode,
    SymbolNode,
    SymbolStyle,
    UnaryOpNode,
    math_ir_to_typst,
)
from processors.math_extraction_poc.builder import extract_math_from_pdf
from processors.math_extraction_poc.models import DecisionOutcome
from qa.structure import _check_typst_math_fidelity


_HAS_TYPST = shutil.which("typst") is not None


def strip_provenance(obj: MathExpression | MathNode) -> MathExpression | MathNode:
    """Return a copy of a MathIR tree with all SourceProvenance metadata cleared for structural equality."""
    if isinstance(obj, MathExpression):
        return replace(obj, root=strip_provenance(obj.root), provenance=None)  # type: ignore[arg-type]
    if isinstance(obj, (SymbolNode, NumberNode)):
        return replace(obj, provenance=None)
    if isinstance(obj, UnaryOpNode):
        return replace(obj, operand=strip_provenance(obj.operand), provenance=None)  # type: ignore[arg-type]
    if isinstance(obj, BinaryOpNode):
        return replace(
            obj,
            left=strip_provenance(obj.left),  # type: ignore[arg-type]
            right=strip_provenance(obj.right),  # type: ignore[arg-type]
            provenance=None,
        )
    if isinstance(obj, FractionNode):
        return replace(
            obj,
            numerator=strip_provenance(obj.numerator),  # type: ignore[arg-type]
            denominator=strip_provenance(obj.denominator),  # type: ignore[arg-type]
            provenance=None,
        )
    if isinstance(obj, ScriptNode):
        return replace(
            obj,
            base=strip_provenance(obj.base),  # type: ignore[arg-type]
            subscript=strip_provenance(obj.subscript) if obj.subscript is not None else None,  # type: ignore[arg-type]
            superscript=strip_provenance(obj.superscript) if obj.superscript is not None else None,  # type: ignore[arg-type]
            provenance=None,
        )
    if isinstance(obj, DelimitedNode):
        return replace(obj, body=strip_provenance(obj.body), provenance=None)  # type: ignore[arg-type]
    if isinstance(obj, IntervalNode):
        return replace(
            obj,
            lower=strip_provenance(obj.lower),  # type: ignore[arg-type]
            upper=strip_provenance(obj.upper),  # type: ignore[arg-type]
            provenance=None,
        )
    if isinstance(obj, FunctionAppNode):
        return replace(
            obj,
            callee=strip_provenance(obj.callee),  # type: ignore[arg-type]
            args=tuple(strip_provenance(a) for a in obj.args),  # type: ignore[arg-type]
            provenance=None,
        )
    if isinstance(obj, MatrixCellNode):
        return replace(
            obj,
            content=strip_provenance(obj.content) if obj.content is not None else None,  # type: ignore[arg-type]
            provenance=None,
        )
    if isinstance(obj, MatrixRowNode):
        return replace(
            obj,
            cells=tuple(strip_provenance(c) for c in obj.cells),  # type: ignore[arg-type]
            provenance=None,
        )
    if isinstance(obj, MatrixNode):
        return replace(
            obj,
            rows=tuple(strip_provenance(r) for r in obj.rows),  # type: ignore[arg-type]
            provenance=None,
        )
    if isinstance(obj, RelationNode):
        return replace(
            obj,
            left=strip_provenance(obj.left),  # type: ignore[arg-type]
            right=strip_provenance(obj.right),  # type: ignore[arg-type]
            provenance=None,
        )
    if isinstance(obj, EquationLineNode):
        return replace(
            obj,
            lhs=strip_provenance(obj.lhs),  # type: ignore[arg-type]
            rhs=strip_provenance(obj.rhs),  # type: ignore[arg-type]
            provenance=None,
        )
    if isinstance(obj, AlignedEquationsNode):
        return replace(
            obj,
            lines=tuple(strip_provenance(ln) for ln in obj.lines),  # type: ignore[arg-type]
            provenance=None,
        )
    return obj


@dataclass(frozen=True)
class FixtureEvalResult:
    """Four-dimension evaluation record for one PDF fixture."""

    fixture_id: str
    pdf_source: str
    expected_expressions: int
    extracted_regions: int
    exact_matches: int
    geometry_extraction_ok: bool
    ast_construction_ok: bool
    semantic_fidelity_ok: bool
    rendering_ok: bool
    ambiguous_count: int
    unsupported_count: int
    poc_typst_outputs: tuple[str | None, ...]
    prod_engine_outputs: tuple[str, ...]
    notes: str = ""


def _s(name: str, style: str = SymbolStyle.ITALIC.value) -> SymbolNode:
    return SymbolNode(name=name, style=style)


def _n(val: str) -> NumberNode:
    return NumberNode(value=val)


def _compile_typst_fixture(typ_body: str, out_pdf: Path) -> Path:
    typ_path = out_pdf.with_suffix(".typ")
    typ_path.write_text(typ_body, encoding="utf-8")
    subprocess.run(["typst", "compile", str(typ_path), str(out_pdf)], check=True, capture_output=True, text=True)
    return out_pdf


def _check_typst_compile(expr_typst: str, tmp_dir: Path, name: str) -> bool:
    if not _HAS_TYPST:
        return True
    tp = tmp_dir / f"{name}.typ"
    pdf = tmp_dir / f"{name}.pdf"
    tp.write_text(f"$ {expr_typst} $\n", encoding="utf-8")
    proc = subprocess.run(["typst", "compile", str(tp), str(pdf)], capture_output=True, text=True)
    return proc.returncode == 0


def build_ground_truth_fixtures(tmp_dir: Path) -> list[tuple[str, Path, list[MathExpression | None], str]]:
    """Build explicit ground-truth specifications over Stage 4 PDFs + targeted synthetic fixtures."""
    s4_root = Path("workspace/reports/stage4_math_regression")

    def _s4_or_compile(rel: str, typ_code: str) -> Path:
        cand = s4_root / rel / "source.pdf"
        if cand.exists():
            return cand
        return _compile_typst_fixture(typ_code, tmp_dir / f"{rel}.pdf")

    fixtures: list[tuple[str, Path, list[MathExpression | None], str]] = []

    # 1. Stage 4 Fixture 01: Inline + display
    f01 = _s4_or_compile(
        "fixture_01_inline_and_display",
        "#set page(width: 595pt, height: 842pt, margin: 72pt)\n#set text(size: 11pt)\nFor scalar $x_i$ and step $alpha$, compute $f(x_i) = alpha x_i^2 + beta$.\n#v(14pt)\n$ y = f(x) + g(x) quad (1) $\n",
    )
    gt_01 = [
        MathExpression(ScriptNode(_s("x"), subscript=_s("i")), display_mode="inline"),
        MathExpression(_s("alpha"), display_mode="inline"),
        MathExpression(
            RelationNode(
                RelationOp.EQ.value,
                FunctionAppNode(_s("f"), (ScriptNode(_s("x"), subscript=_s("i")),)),
                BinaryOpNode(
                    BinaryOp.ADD.value,
                    BinaryOpNode(
                        BinaryOp.IMPLICIT_MUL.value,
                        _s("alpha"),
                        ScriptNode(_s("x"), subscript=_s("i"), superscript=_n("2")),
                    ),
                    _s("beta"),
                ),
            ),
            display_mode="inline",
        ),
        MathExpression(
            RelationNode(
                RelationOp.EQ.value,
                _s("y"),
                BinaryOpNode(
                    BinaryOp.ADD.value,
                    FunctionAppNode(_s("f"), (_s("x"),)),
                    FunctionAppNode(_s("g"), (_s("x"),)),
                ),
            ),
            display_mode="display",
            equation_tag="1",
        ),
    ]
    fixtures.append(("stage4_fixture_01_inline_display", f01, gt_01, "Stage 4 digital inline & display math"))

    # 2. Stage 4 Fixture 02: Fractions + 3-level nested fraction
    f02 = _s4_or_compile(
        "fixture_02_fractions_nested",
        "#set page(width: 595pt, height: 842pt, margin: 72pt)\n#set text(size: 11pt)\n$ y = frac(partial f, partial x) + frac(1, 2) quad (1) $\n#v(14pt)\n$ z = frac(frac(a, b), c) quad (2) $\n",
    )
    gt_02 = [
        MathExpression(
            RelationNode(
                RelationOp.EQ.value,
                _s("y"),
                BinaryOpNode(
                    BinaryOp.ADD.value,
                    FractionNode(
                        BinaryOpNode(BinaryOp.IMPLICIT_MUL.value, _s("partial"), _s("f")),
                        BinaryOpNode(BinaryOp.IMPLICIT_MUL.value, _s("partial"), _s("x")),
                    ),
                    FractionNode(_n("1"), _n("2")),
                ),
            ),
            equation_tag="1",
        ),
        MathExpression(
            RelationNode(
                RelationOp.EQ.value,
                _s("z"),
                FractionNode(FractionNode(_s("a"), _s("b")), _s("c")),
            ),
            equation_tag="2",
        ),
    ]
    fixtures.append(("stage4_fixture_02_nested_fraction", f02, gt_02, "Stage 4 nested 3-level fraction"))

    # 3. Stage 4 Fixture 03: Scripts, delimiters, interval notation
    f03 = _s4_or_compile(
        "fixture_03_scripts_delimiters_intervals",
        "#set page(width: 595pt, height: 842pt, margin: 72pt)\n#set text(size: 11pt)\nLet weights $w_j^t$ and vectors $x_i^2$ range over $x in [0, 1) union (1, 2]$.\n#v(14pt)\n$ S = ((a^2 + [b_2 + \\{c_3^k\\}])) quad (1) $\n",
    )
    gt_03 = [
        MathExpression(ScriptNode(_s("w"), subscript=_s("j"), superscript=_s("t")), display_mode="inline"),
        MathExpression(ScriptNode(_s("x"), subscript=_s("i"), superscript=_n("2")), display_mode="inline"),
        MathExpression(
            RelationNode(
                RelationOp.IN.value,
                _s("x"),
                BinaryOpNode(
                    BinaryOp.UNION.value,
                    IntervalNode(_n("0"), _n("1"), left_closed=True, right_closed=False),
                    IntervalNode(_n("1"), _n("2"), left_closed=False, right_closed=True),
                ),
            ),
            display_mode="inline",
        ),
        MathExpression(
            RelationNode(
                RelationOp.EQ.value,
                _s("S"),
                DelimitedNode(
                    DelimiterKind.PAREN.value,
                    DelimitedNode(
                        DelimiterKind.PAREN.value,
                        BinaryOpNode(
                            BinaryOp.ADD.value,
                            ScriptNode(_s("a"), superscript=_n("2")),
                            DelimitedNode(
                                DelimiterKind.BRACKET.value,
                                BinaryOpNode(
                                    BinaryOp.ADD.value,
                                    ScriptNode(_s("b"), subscript=_n("2")),
                                    DelimitedNode(
                                        DelimiterKind.BRACE.value,
                                        ScriptNode(_s("c"), subscript=_n("3"), superscript=_s("k")),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
            equation_tag="1",
        ),
    ]
    fixtures.append(("stage4_fixture_03_scripts_intervals", f03, gt_03, "Stage 4 scripts, nested delimiters & intervals"))

    # 4. Stage 4 Fixture 04: Sparse 3x3 bracketed matrix + activation fn
    f04 = _s4_or_compile(
        "fixture_04_matrices_and_fallback",
        '#set page(width: 595pt, height: 842pt, margin: 72pt)\n#set text(size: 11pt)\n$ J = mat(delim: "[", a, , 0; , b, ; 0, , c) quad (1) $\n#v(14pt)\n$ h(x) = sigma(x) + 1 quad (2) $\n',
    )
    gt_04 = [
        MathExpression(
            RelationNode(
                RelationOp.EQ.value,
                _s("J"),
                MatrixNode(
                    delim=MatrixDelimiter.BRACKET.value,
                    rows=(
                        MatrixRowNode((MatrixCellNode(_s("a")), MatrixCellNode(None), MatrixCellNode(_n("0")))),
                        MatrixRowNode((MatrixCellNode(None), MatrixCellNode(_s("b")), MatrixCellNode(None))),
                        MatrixRowNode((MatrixCellNode(_n("0")), MatrixCellNode(None), MatrixCellNode(_s("c")))),
                    ),
                ),
            ),
            equation_tag="1",
        ),
        MathExpression(
            RelationNode(
                RelationOp.EQ.value,
                FunctionAppNode(_s("h"), (_s("x"),)),
                BinaryOpNode(BinaryOp.ADD.value, FunctionAppNode(_s("sigma"), (_s("x"),)), _n("1")),
            ),
            equation_tag="2",
        ),
    ]
    fixtures.append(("stage4_fixture_04_sparse_matrix", f04, gt_04, "Stage 4 sparse 3x3 bracketed matrix"))

    # 5. Stage 4 Fixture 05: Intentionally ambiguous single-line double-relation (must NOT silently fabricate AST)
    f05 = _s4_or_compile(
        "fixture_05_multiline_aligned",
        "#set page(width: 595pt, height: 842pt, margin: 72pt)\n#set text(size: 11pt)\n$ f(x) = a x + b g(x) = c x + d quad (1) $\n",
    )
    fixtures.append(("stage4_fixture_05_ambiguous_singleline", f05, [None], "Expected AMBIGUOUS outcome on single-line double '='"))

    # 6. True multiline aligned Typst equations
    if _HAS_TYPST:
        f_aligned = _compile_typst_fixture(
            "#set page(width: 595pt, height: 842pt, margin: 72pt)\n#set text(size: 11pt)\n"
            "Aligned system of two equations:\n#v(12pt)\n"
            "$ f(x) &= a x + b \\ g(x) &= c x + d quad (1) $\n",
            tmp_dir / "true_aligned.pdf",
        )
        gt_aligned = [
            MathExpression(
                AlignedEquationsNode(
                    lines=(
                        EquationLineNode(
                            FunctionAppNode(_s("f"), (_s("x"),)),
                            RelationOp.EQ.value,
                            BinaryOpNode(BinaryOp.ADD.value, BinaryOpNode(BinaryOp.IMPLICIT_MUL.value, _s("a"), _s("x")), _s("b")),
                        ),
                        EquationLineNode(
                            FunctionAppNode(_s("g"), (_s("x"),)),
                            RelationOp.EQ.value,
                            BinaryOpNode(BinaryOp.ADD.value, BinaryOpNode(BinaryOp.IMPLICIT_MUL.value, _s("c"), _s("x")), _s("d")),
                            tag="1",
                        ),
                    )
                )
            )
        ]
        fixtures.append(("synthetic_true_aligned_equations", f_aligned, gt_aligned, "True 2-line aligned equations"))

    # 7. Stage 4 Fixture 07: Rotated 90 & 270
    f07 = s4_root / "fixture_07_rotated_90_270" / "source.pdf"
    if f07.exists():
        gt_07 = [
            MathExpression(
                RelationNode(
                    RelationOp.EQ.value,
                    ScriptNode(_s("y"), subscript=_n("1")),
                    BinaryOpNode(
                        BinaryOp.ADD.value,
                        FunctionAppNode(_s("f"), (_s("x"),)),
                        DelimitedNode(DelimiterKind.PAREN.value, BinaryOpNode(BinaryOp.DIV.value, _s("a"), _s("b"))),
                    ),
                ),
                equation_tag="1",
            ),
            MathExpression(
                RelationNode(
                    RelationOp.EQ.value,
                    ScriptNode(_s("y"), subscript=_n("2")),
                    BinaryOpNode(
                        BinaryOp.ADD.value,
                        FunctionAppNode(_s("f"), (_s("x"),)),
                        DelimitedNode(DelimiterKind.PAREN.value, BinaryOpNode(BinaryOp.DIV.value, _s("a"), _s("b"))),
                    ),
                ),
                equation_tag="2",
            ),
        ]
        fixtures.append(("stage4_fixture_07_rotated_90_270", f07, gt_07, "Stage 4 rotated 90/270 pages"))

    # 8. Stage 4 Fixture 08: Shifted CropBox + rot 90
    f08 = s4_root / "fixture_08_cropbox_and_rot90" / "source.pdf"
    if f08.exists():
        gt_08 = [
            MathExpression(
                RelationNode(
                    RelationOp.EQ.value,
                    ScriptNode(_s("z"), subscript=_n("1")),
                    BinaryOpNode(
                        BinaryOp.ADD.value,
                        ScriptNode(_s("x"), superscript=_n("2")),
                        ScriptNode(_s("y"), superscript=_n("2")),
                    ),
                ),
                equation_tag="1",
            ),
            MathExpression(
                RelationNode(
                    RelationOp.EQ.value,
                    ScriptNode(_s("z"), subscript=_n("2")),
                    BinaryOpNode(
                        BinaryOp.ADD.value,
                        ScriptNode(_s("x"), superscript=_n("2")),
                        ScriptNode(_s("y"), superscript=_n("2")),
                    ),
                ),
                equation_tag="2",
            ),
        ]
        fixtures.append(("stage4_fixture_08_cropbox_rot90", f08, gt_08, "Stage 4 shifted CropBox + rot 90"))

    # 9. Close independent equations (must stay separate) + 10. Two-column math isolation
    if _HAS_TYPST:
        f_indep = _compile_typst_fixture(
            "#set page(width: 595pt, height: 842pt, margin: 72pt)\n#set text(size: 11pt)\n"
            "$ a = b + 1 quad (1) $\n#v(6pt)\n$ c = d + 2 quad (2) $\n",
            tmp_dir / "close_independent.pdf",
        )
        gt_indep = [
            MathExpression(RelationNode(RelationOp.EQ.value, _s("a"), BinaryOpNode(BinaryOp.ADD.value, _s("b"), _n("1"))), equation_tag="1"),
            MathExpression(RelationNode(RelationOp.EQ.value, _s("c"), BinaryOpNode(BinaryOp.ADD.value, _s("d"), _n("2"))), equation_tag="2"),
        ]
        fixtures.append(("synthetic_close_independent_equations", f_indep, gt_indep, "Close independent equations remain separate"))

        f_twocol = _compile_typst_fixture(
            "#set page(width: 595pt, height: 842pt, margin: 54pt, columns: 2)\n#set text(size: 10.5pt)\n"
            "Left column explains linear mapping $u = x + 1$ across multiple words.\n"
            "#v(8pt)\n$ y = m x + 1 quad (1) $\n"
            "#colbreak()\n"
            "Right column explains quadratic cost $v = z + 2$ across multiple words.\n"
            "#v(8pt)\n$ w = k z + 2 quad (2) $\n",
            tmp_dir / "two_column_math.pdf",
        )
        gt_twocol = [
            MathExpression(RelationNode(RelationOp.EQ.value, _s("u"), BinaryOpNode(BinaryOp.ADD.value, _s("x"), _n("1"))), display_mode="inline"),
            MathExpression(RelationNode(RelationOp.EQ.value, _s("y"), BinaryOpNode(BinaryOp.ADD.value, BinaryOpNode(BinaryOp.IMPLICIT_MUL.value, _s("m"), _s("x")), _n("1"))), equation_tag="1"),
            MathExpression(RelationNode(RelationOp.EQ.value, _s("v"), BinaryOpNode(BinaryOp.ADD.value, _s("z"), _n("2"))), display_mode="inline"),
            MathExpression(RelationNode(RelationOp.EQ.value, _s("w"), BinaryOpNode(BinaryOp.ADD.value, BinaryOpNode(BinaryOp.IMPLICIT_MUL.value, _s("k"), _s("z")), _n("2"))), equation_tag="2"),
        ]
        fixtures.append(("synthetic_two_column_isolation", f_twocol, gt_twocol, "Two-column gutter isolates left/right equations"))

    return fixtures


def run_stage8_evaluation() -> dict[str, Any]:
    """Run full 4-dimension evaluation, Stage 4 comparison, and Termux performance benchmark."""
    parser = PDFParser()
    per_fixture: list[FixtureEvalResult] = []
    totals = {
        "total_evaluated_expressions": 0,
        "exact_structure_matches": 0,
        "false_fraction_detections": 0,
        "missed_fraction_detections": 0,
        "incorrect_num_den_associations": 0,
        "false_script_associations": 0,
        "matrix_row_col_errors": 0,
        "incorrect_empty_cell_inference": 0,
        "delimiter_mismatches": 0,
        "false_equation_merges": 0,
        "false_equation_splits": 0,
        "ambiguous_cases": 0,
        "unsupported_cases": 0,
    }

    tracemalloc.start()
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        fixtures = build_ground_truth_fixtures(td_p)
        for idx, (fid, pdf_path, gt_list, note) in enumerate(fixtures):
            pages = extract_math_from_pdf(pdf_path)
            regions = [reg for pg in pages for reg in pg.regions]
            prod_ir = parser.extract(str(pdf_path), td_p / f"prod_{idx}", ocr_mode="off")
            prod_eqs = tuple(
                str((b.formatting or {}).get("math_typst") or b.source_text or "")
                for b in prod_ir.blocks
                if b.block_type == "equation"
            )

            expected_count = len(gt_list)
            totals["total_evaluated_expressions"] += expected_count

            if len(regions) < expected_count:
                totals["false_equation_merges"] += expected_count - len(regions)
            elif len(regions) > expected_count:
                totals["false_equation_splits"] += len(regions) - expected_count

            matches = 0
            ambig = 0
            unsup = 0
            render_ok = True
            for r_i, gt in enumerate(gt_list):
                if r_i >= len(regions):
                    continue
                reg = regions[r_i]
                if gt is None:
                    if reg.outcome == DecisionOutcome.AMBIGUOUS.value:
                        matches += 1
                        ambig += 1
                    elif reg.outcome == DecisionOutcome.UNSUPPORTED_STRUCTURE.value:
                        unsup += 1
                    continue

                if reg.outcome != DecisionOutcome.ACCEPTED.value or reg.expression is None:
                    if reg.outcome == DecisionOutcome.AMBIGUOUS.value:
                        ambig += 1
                    elif reg.outcome == DecisionOutcome.UNSUPPORTED_STRUCTURE.value:
                        unsup += 1
                    render_ok = False
                    continue

                if strip_provenance(reg.expression) == strip_provenance(gt):
                    matches += 1
                else:
                    # Attribute mismatch category explicitly
                    gt_root = strip_provenance(gt.root)  # type: ignore[arg-type]
                    ex_root = strip_provenance(reg.expression.root)
                    if isinstance(gt_root, FractionNode) or (isinstance(gt_root, RelationNode) and isinstance(gt_root.right, FractionNode)):
                        totals["incorrect_num_den_associations"] += 1
                    elif isinstance(gt_root, MatrixNode) or (isinstance(gt_root, RelationNode) and isinstance(gt_root.right, MatrixNode)):
                        totals["matrix_row_col_errors"] += 1
                    elif isinstance(gt_root, ScriptNode):
                        totals["false_script_associations"] += 1
                    elif isinstance(gt_root, (DelimitedNode, IntervalNode)):
                        totals["delimiter_mismatches"] += 1

                if reg.typst_output:
                    qa_bad = _check_typst_math_fidelity(reg.typst_output)
                    compiled = _check_typst_compile(reg.typst_output, td_p, f"{fid}_{r_i}")
                    if qa_bad or not compiled:
                        render_ok = False

            totals["exact_structure_matches"] += matches
            totals["ambiguous_cases"] += ambig
            totals["unsupported_cases"] += unsup

            exact_all = (matches == expected_count and len(regions) == expected_count)
            per_fixture.append(
                FixtureEvalResult(
                    fixture_id=fid,
                    pdf_source=str(pdf_path),
                    expected_expressions=expected_count,
                    extracted_regions=len(regions),
                    exact_matches=matches,
                    geometry_extraction_ok=(len(regions) == expected_count),
                    ast_construction_ok=all((gt is None and r.outcome == DecisionOutcome.AMBIGUOUS.value) or (gt is not None and r.expression is not None) for gt, r in zip(gt_list, regions)) and len(regions) == expected_count,
                    semantic_fidelity_ok=exact_all,
                    rendering_ok=render_ok,
                    ambiguous_count=ambig,
                    unsupported_count=unsup,
                    poc_typst_outputs=tuple(r.typst_output for r in regions),
                    prod_engine_outputs=prod_eqs,
                    notes=note,
                )
            )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    denom = max(1, totals["total_evaluated_expressions"])
    totals["exact_structure_match_rate"] = round(totals["exact_structure_matches"] / denom, 4)
    return {
        "totals": totals,
        "fixtures": per_fixture,
        "elapsed_ms": round(elapsed_ms, 2),
        "peak_memory_bytes": peak_bytes,
    }
