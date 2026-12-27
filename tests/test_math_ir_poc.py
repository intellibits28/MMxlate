"""Stage 7 isolated MathIR Proof-of-Concept evaluation and comparison suite."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
import tracemalloc
import unittest
from pathlib import Path

from parsers.pdf import PDFParser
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
    MATH_IR_SCHEMA_VERSION,
    MathExpression,
    MathIREvaluationRecord,
    MathIRValidationError,
    MatrixCellNode,
    MatrixDelimiter,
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
    compute_math_ir_hash,
    math_ir_from_dict,
    math_ir_from_json,
    math_ir_to_dict,
    math_ir_to_json,
    math_ir_to_typst,
    math_ir_to_typst_snippet,
    validate_math_ir,
)
from qa.structure import _check_typst_math_fidelity


_HAS_TYPST = shutil.which("typst") is not None


def _sym(name: str, style: str = SymbolStyle.ITALIC.value) -> SymbolNode:
    return SymbolNode(name=name, style=style)


def _num(val: str) -> NumberNode:
    return NumberNode(value=val)


def build_stage7_evaluation_cases() -> dict[str, MathExpression]:
    """Construct the 8 required MathIR evaluation expressions with explicit source provenance."""
    # Case 1: Nested fraction z = ((a/b)/c) (2) (Stage 4 fixture_02)
    case_1 = MathExpression(
        root=RelationNode(
            op=RelationOp.EQ.value,
            left=_sym("z"),
            right=FractionNode(
                numerator=FractionNode(numerator=_sym("a"), denominator=_sym("b")),
                denominator=_sym("c"),
            ),
        ),
        equation_tag="2",
        provenance=SourceProvenance(
            source_page=1,
            bbox=(270.33, 231.9, 324.67, 260.32),
            source_text="z = frac(frac(a, b), c) quad (2)",
            block_id="blk_0005",
            origin=ConstructionOrigin.MANUAL_AST.value,
        ),
    )

    # Case 2: Superscripts and subscripts x_i^2, J_w, J_(bold(w))
    case_2 = MathExpression(
        root=BinaryOpNode(
            op=BinaryOp.ADD.value,
            left=ScriptNode(
                base=_sym("x"),
                subscript=_sym("i"),
                superscript=_num("2"),
            ),
            right=BinaryOpNode(
                op=BinaryOp.ADD.value,
                left=ScriptNode(base=_sym("J"), subscript=_sym("w")),
                right=ScriptNode(
                    base=_sym("J"),
                    subscript=_sym("w", style=SymbolStyle.BOLD.value),
                ),
            ),
        ),
        display_mode="inline",
        provenance=SourceProvenance(
            source_page=1,
            bbox=(72.0, 120.0, 220.0, 138.0),
            source_text="x_i^2 + J_w + J_(bold(w))",
            origin=ConstructionOrigin.MANUAL_AST.value,
        ),
    )

    # Case 3: Sparse 3x3 matrix with explicit empty cells (Stage 4 fixture_04)
    case_3 = MathExpression(
        root=RelationNode(
            op=RelationOp.EQ.value,
            left=_sym("J"),
            right=MatrixNode(
                delim=MatrixDelimiter.BRACKET.value,
                rows=(
                    MatrixRowNode(
                        cells=(
                            MatrixCellNode(_sym("a")),
                            MatrixCellNode(None),
                            MatrixCellNode(_num("0")),
                        )
                    ),
                    MatrixRowNode(
                        cells=(
                            MatrixCellNode(None),
                            MatrixCellNode(_sym("b")),
                            MatrixCellNode(None),
                        )
                    ),
                    MatrixRowNode(
                        cells=(
                            MatrixCellNode(_num("0")),
                            MatrixCellNode(None),
                            MatrixCellNode(_sym("c")),
                        )
                    ),
                ),
            ),
        ),
        equation_tag="1",
        provenance=SourceProvenance(
            source_page=1,
            bbox=(253.07, 151.18, 341.93, 193.09),
            source_text='J = mat(delim: "[", a, , 0; , b, ; 0, , c) quad (1)',
            block_id="blk_0003",
            origin=ConstructionOrigin.MANUAL_AST.value,
        ),
    )

    # Case 4: Matrix delimiters with square brackets [A] distinct from (A)
    case_4 = MathExpression(
        root=RelationNode(
            op=RelationOp.EQ.value,
            left=_sym("A"),
            right=MatrixNode(
                delim=MatrixDelimiter.BRACKET.value,
                rows=(
                    MatrixRowNode(cells=(MatrixCellNode(_num("1")), MatrixCellNode(_num("2")))),
                    MatrixRowNode(cells=(MatrixCellNode(_num("3")), MatrixCellNode(_num("4")))),
                ),
            ),
        ),
        provenance=SourceProvenance(
            source_page=1,
            source_text='A = mat(delim: "[", 1, 2; 3, 4)',
            origin=ConstructionOrigin.MANUAL_AST.value,
        ),
    )

    # Case 5: Inequality relation x != y
    case_5 = MathExpression(
        root=RelationNode(
            op=RelationOp.NE.value,
            left=_sym("x"),
            right=_sym("y"),
        ),
        display_mode="inline",
        provenance=SourceProvenance(
            source_page=18,
            source_text="x ≠ y",
            origin=ConstructionOrigin.MANUAL_AST.value,
        ),
    )

    # Case 6: Function composition (f ∘ g)(x) = f(g(x))
    case_6 = MathExpression(
        root=RelationNode(
            op=RelationOp.EQ.value,
            left=FunctionAppNode(
                callee=BinaryOpNode(op=BinaryOp.COMPOSE.value, left=_sym("f"), right=_sym("g")),
                args=(_sym("x"),),
            ),
            right=FunctionAppNode(
                callee=_sym("f"),
                args=(FunctionAppNode(callee=_sym("g"), args=(_sym("x"),)),),
            ),
        ),
        provenance=SourceProvenance(
            source_page=27,
            source_text="(f ∘ g)(x) = f(g(x))",
            origin=ConstructionOrigin.MANUAL_AST.value,
        ),
    )

    # Case 7: Multi-line aligned equations (Stage 4 fixture_05)
    case_7 = MathExpression(
        root=AlignedEquationsNode(
            lines=(
                EquationLineNode(
                    lhs=FunctionAppNode(callee=_sym("f"), args=(_sym("x"),)),
                    relation=RelationOp.EQ.value,
                    rhs=BinaryOpNode(
                        op=BinaryOp.ADD.value,
                        left=BinaryOpNode(op=BinaryOp.IMPLICIT_MUL.value, left=_sym("a"), right=_sym("x")),
                        right=_sym("b"),
                    ),
                ),
                EquationLineNode(
                    lhs=FunctionAppNode(callee=_sym("g"), args=(_sym("x"),)),
                    relation=RelationOp.EQ.value,
                    rhs=BinaryOpNode(
                        op=BinaryOp.ADD.value,
                        left=BinaryOpNode(op=BinaryOp.IMPLICIT_MUL.value, left=_sym("c"), right=_sym("x")),
                        right=_sym("d"),
                    ),
                    tag="1",
                ),
            )
        ),
        provenance=SourceProvenance(
            source_page=1,
            bbox=(218.9, 149.32, 376.1, 160.32),
            source_text="f(x) &= a x + b \\ g(x) &= c x + d (1)",
            block_id="blk_0003",
            origin=ConstructionOrigin.MANUAL_AST.value,
        ),
    )

    # Case 8a: Nested delimiters S = ((a^2 + [b_2 + {c_3^k}])) (1) (Stage 4 fixture_03 display)
    case_8_delims = MathExpression(
        root=RelationNode(
            op=RelationOp.EQ.value,
            left=_sym("S"),
            right=DelimitedNode(
                kind=DelimiterKind.PAREN.value,
                body=DelimitedNode(
                    kind=DelimiterKind.PAREN.value,
                    body=BinaryOpNode(
                        op=BinaryOp.ADD.value,
                        left=ScriptNode(base=_sym("a"), superscript=_num("2")),
                        right=DelimitedNode(
                            kind=DelimiterKind.BRACKET.value,
                            body=BinaryOpNode(
                                op=BinaryOp.ADD.value,
                                left=ScriptNode(base=_sym("b"), subscript=_num("2")),
                                right=DelimitedNode(
                                    kind=DelimiterKind.BRACE.value,
                                    body=ScriptNode(
                                        base=_sym("c"),
                                        subscript=_num("3"),
                                        superscript=_sym("k"),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        ),
        equation_tag="1",
        provenance=SourceProvenance(
            source_page=1,
            bbox=(224.89, 146.83, 370.11, 164.54),
            source_text="S = ((a^2 + [b_2 + {c_3^k}])) (1)",
            block_id="blk_0003",
            origin=ConstructionOrigin.MANUAL_AST.value,
        ),
    )

    # Case 8b: Interval notation x in [0, 1) union (1, 2] (Stage 4 fixture_03 inline)
    case_8_interval = MathExpression(
        root=RelationNode(
            op=RelationOp.IN.value,
            left=_sym("x"),
            right=BinaryOpNode(
                op=BinaryOp.UNION.value,
                left=IntervalNode(lower=_num("0"), upper=_num("1"), left_closed=True, right_closed=False),
                right=IntervalNode(lower=_num("1"), upper=_num("2"), left_closed=False, right_closed=True),
            ),
        ),
        display_mode="inline",
        provenance=SourceProvenance(
            source_page=1,
            source_text="x ∈ [0, 1) ∪ (1, 2]",
            origin=ConstructionOrigin.MANUAL_AST.value,
        ),
    )

    return {
        "case_1_nested_fraction": case_1,
        "case_2_scripts": case_2,
        "case_3_sparse_matrix": case_3,
        "case_4_matrix_brackets": case_4,
        "case_5_inequality": case_5,
        "case_6_function_composition": case_6,
        "case_7_aligned_equations": case_7,
        "case_8a_nested_delimiters": case_8_delims,
        "case_8b_interval_notation": case_8_interval,
    }


def _compile_typst_math_expr(expr_body: str, out_pdf: Path) -> subprocess.CompletedProcess[str]:
    typ_path = out_pdf.with_suffix(".typ")
    typ_path.write_text(f"$ {expr_body} $\n", encoding="utf-8")
    return subprocess.run(
        ["typst", "compile", str(typ_path), str(out_pdf)],
        capture_output=True,
        text=True,
    )


class TestMathIRProofOfConcept(unittest.TestCase):
    """Evaluate MathIR tree construction, serialization, Typst output, and engine comparison."""

    def test_01_all_required_evaluation_cases_roundtrip_and_typst(self) -> None:
        cases = build_stage7_evaluation_cases()
        expected_typst = {
            "case_1_nested_fraction": "z = frac(frac(a, b), c) quad (2)",
            "case_2_scripts": "x_i^2 + J_w + J_(bold(w))",
            "case_3_sparse_matrix": 'J = mat(delim: "[", a, , 0; , b, ; 0, , c) quad (1)',
            "case_4_matrix_brackets": 'A = mat(delim: "[", 1, 2; 3, 4)',
            "case_5_inequality": "x != y",
            "case_6_function_composition": "(f circle.small g)(x) = f(g(x))",
            "case_7_aligned_equations": "f(x) &= a x + b \\\ng(x) &= c x + d quad (1)",
            "case_8a_nested_delimiters": r"S = ((a^2 + [b_2 + \{c_3^k\}])) quad (1)",
            "case_8b_interval_notation": "x in [0, 1) union (1, 2]",
        }

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for name, expr in cases.items():
                with self.subTest(case=name):
                    # 1. Structural validation passes
                    self.assertEqual(validate_math_ir(expr, strict=True), [])

                    # 2. Deterministic JSON round-trip preserves structure and provenance
                    raw_json_1 = math_ir_to_json(expr)
                    raw_json_2 = math_ir_to_json(expr)
                    self.assertEqual(raw_json_1, raw_json_2)
                    self.assertEqual(compute_math_ir_hash(expr), compute_math_ir_hash(expr))

                    reconstructed = math_ir_from_json(raw_json_1)
                    self.assertEqual(reconstructed, expr)
                    self.assertEqual(math_ir_to_json(reconstructed), raw_json_1)

                    # 3. Expected Typst math rendering
                    rendered = math_ir_to_typst(expr)
                    self.assertEqual(rendered, expected_typst[name])
                    self.assertEqual(math_ir_to_typst(reconstructed), rendered)

                    # 4. Structural QA fidelity passes with zero issues
                    self.assertEqual(_check_typst_math_fidelity(rendered), [])

                    # 5. Real Typst compiler accepts the output
                    if _HAS_TYPST:
                        proc = _compile_typst_math_expr(rendered, td_p / f"{name}.pdf")
                        self.assertEqual(proc.returncode, 0, msg=f"{name} typst failed: {proc.stderr}")

        # Verify Case 3 sparse empty cells explicitly match coordinates {(0,1), (1,0), (1,2), (2,1)}
        mat = cases["case_3_sparse_matrix"].root.right  # type: ignore[union-attr]
        assert isinstance(mat, MatrixNode)
        empty_coords = {
            (r_idx, c_idx)
            for r_idx, row in enumerate(mat.rows)
            for c_idx, cell in enumerate(row.cells)
            if cell.is_empty
        }
        self.assertEqual(empty_coords, {(0, 1), (1, 0), (1, 2), (2, 1)})

        # Verify snippet wrapper respects display_mode ("inline" vs "display")
        self.assertEqual(math_ir_to_typst_snippet(cases["case_5_inequality"]), "$x != y$")
        self.assertEqual(math_ir_to_typst_snippet(cases["case_1_nested_fraction"]), "$ z = frac(frac(a, b), c) quad (2) $")

    def test_02_semantically_significant_distinctions_preserved(self) -> None:
        # 1. Nested fraction associativity: ((a/b)/c) != (a/(b/c)) != (b/c)^a
        f_left_assoc = FractionNode(FractionNode(_sym("a"), _sym("b")), _sym("c"))
        f_right_assoc = FractionNode(_sym("a"), FractionNode(_sym("b"), _sym("c")))
        f_raised = ScriptNode(base=FractionNode(_sym("b"), _sym("c")), superscript=_sym("a"))
        self.assertEqual(len({compute_math_ir_hash(f_left_assoc), compute_math_ir_hash(f_right_assoc), compute_math_ir_hash(f_raised)}), 3)
        self.assertEqual(math_ir_to_typst(f_left_assoc), "frac(frac(a, b), c)")
        self.assertEqual(math_ir_to_typst(f_right_assoc), "frac(a, frac(b, c))")
        self.assertEqual(math_ir_to_typst(f_raised), "(frac(b, c))^a")

        # 2. Scalar vs bold vector subscripts and swapped scripts
        jw_scalar = ScriptNode(_sym("J"), subscript=_sym("w", SymbolStyle.ITALIC.value))
        jw_vector = ScriptNode(_sym("J"), subscript=_sym("w", SymbolStyle.BOLD.value))
        self.assertNotEqual(jw_scalar, jw_vector)
        self.assertNotEqual(compute_math_ir_hash(jw_scalar), compute_math_ir_hash(jw_vector))
        self.assertEqual(math_ir_to_typst(jw_scalar), "J_w")
        self.assertEqual(math_ir_to_typst(jw_vector), "J_(bold(w))")

        x_i_2 = ScriptNode(_sym("x"), subscript=_sym("i"), superscript=_num("2"))
        x_2_i = ScriptNode(_sym("x"), subscript=_num("2"), superscript=_sym("i"))
        self.assertNotEqual(x_i_2, x_2_i)
        self.assertEqual(math_ir_to_typst(x_i_2), "x_i^2")
        self.assertEqual(math_ir_to_typst(x_2_i), "x_2^i")

        # 3. Equality vs inequality & operator symbols
        eq_rel = RelationNode(RelationOp.EQ.value, _sym("x"), _sym("y"))
        ne_rel = RelationNode(RelationOp.NE.value, _sym("x"), _sym("y"))
        self.assertNotEqual(eq_rel, ne_rel)
        self.assertEqual(math_ir_to_typst(eq_rel), "x = y")
        self.assertEqual(math_ir_to_typst(ne_rel), "x != y")

        # 4. Matrix delimiters: bracket vs paren vs brace vs bar vs double_bar vs none
        row = MatrixRowNode((MatrixCellNode(_sym("a")), MatrixCellNode(_sym("b"))))
        delim_outputs = {
            delim.value: math_ir_to_typst(MatrixNode((row,), delim=delim.value))
            for delim in MatrixDelimiter
        }
        self.assertEqual(len(set(delim_outputs.values())), len(MatrixDelimiter))
        self.assertIn('delim: "["', delim_outputs["bracket"])

        # 5. Half-open / open / closed interval endpoint sensitivity
        intervals = [
            IntervalNode(_num("0"), _num("1"), left_closed=True, right_closed=False),
            IntervalNode(_num("0"), _num("1"), left_closed=False, right_closed=True),
            IntervalNode(_num("0"), _num("1"), left_closed=True, right_closed=True),
            IntervalNode(_num("0"), _num("1"), left_closed=False, right_closed=False),
        ]
        self.assertEqual(len({math_ir_to_typst(iv) for iv in intervals}), 4)
        self.assertEqual(
            [math_ir_to_typst(iv) for iv in intervals],
            ["[0, 1)", "(0, 1]", "[0, 1]", "(0, 1)"],
        )

    def test_03_validation_and_malformed_input_rejection(self) -> None:
        # Jagged matrix rejected
        jagged = MatrixNode(
            rows=(
                MatrixRowNode((MatrixCellNode(_num("1")), MatrixCellNode(_num("2")), MatrixCellNode(_num("3")))),
                MatrixRowNode((MatrixCellNode(_num("4")), MatrixCellNode(_num("5")))),
            ),
            delim=MatrixDelimiter.BRACKET.value,
        )
        issues = validate_math_ir(jagged)
        self.assertTrue(any("jagged_matrix_rows" in msg for msg in issues))
        with self.assertRaises(MathIRValidationError):
            validate_math_ir(jagged, strict=True)

        # Incomplete ScriptNode (no sub and no super)
        empty_script = ScriptNode(base=_sym("x"))
        self.assertTrue(any("incomplete_script" in msg for msg in validate_math_ir(empty_script)))

        # Bad schema version & unknown node_type in deserialization
        with self.assertRaises(ValueError):
            math_ir_from_dict({"node_type": "MathExpression", "schema_version": "99.0", "root": math_ir_to_dict(_sym("x"))})
        with self.assertRaises(ValueError):
            math_ir_from_dict({"node_type": "UnknownMathNode"})

        # Bad provenance (source_page=0, inverted bbox)
        bad_prov_expr = MathExpression(
            root=UnaryOpNode(UnaryOp.NEG.value, _sym("x")),
            provenance=SourceProvenance(source_page=0, bbox=(50.0, 20.0, 10.0, 40.0)),
        )
        prov_issues = validate_math_ir(bad_prov_expr)
        self.assertTrue(any("source_page" in msg for msg in prov_issues))
        self.assertTrue(any("inverted bbox" in msg for msg in prov_issues))

    def test_04_comparison_with_existing_engine_stage4_limitations(self) -> None:
        """Measure existing PDFParser geometry limitations side-by-side without inflating MathIR claims."""
        cases = build_stage7_evaluation_cases()
        stage4_root = Path("workspace/reports/stage4_math_regression")

        def _obtain_fixture_pdf(rel_dir: str, typ_fallback: str, tmp_dir: Path) -> Path:
            candidate = stage4_root / rel_dir / "source.pdf"
            if candidate.exists():
                return candidate
            if not _HAS_TYPST:
                self.skipTest("Neither Stage 4 artifact PDF nor typst CLI is available")
            out_pdf = tmp_dir / f"{rel_dir}.pdf"
            typ_path = out_pdf.with_suffix(".typ")
            typ_path.write_text(typ_fallback, encoding="utf-8")
            subprocess.run(["typst", "compile", str(typ_path), str(out_pdf)], check=True, capture_output=True)
            return out_pdf

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Stage 4 Limitation 1: three-level nested fraction z = ((a/b)/c)
            f02_pdf = _obtain_fixture_pdf(
                "fixture_02_fractions_nested",
                "#set page(width: 595pt, height: 842pt, margin: 72pt)\n#set text(size: 11pt)\n$ z = frac(frac(a, b), c) quad (2) $\n",
                td_p,
            )
            ir_02 = PDFParser().extract(str(f02_pdf), td_p / "ext_02", ocr_mode="off")
            eqs_02 = [b for b in ir_02.blocks if b.block_type == "equation"]
            nested_eq = next(b for b in eqs_02 if "( 2 )" in ((b.formatting or {}).get("math_typst") or ""))
            engine_nested_typst = str((nested_eq.formatting or {}).get("math_typst") or "")

            # Confirm documented existing engine mis-association still occurs
            self.assertNotIn("frac(frac(", engine_nested_typst.replace(" ", ""))
            self.assertIn("frac(", engine_nested_typst)

            # MathIR manually constructed AST represents true structure accurately, with honest origin flags
            mathir_nested_typst = math_ir_to_typst(cases["case_1_nested_fraction"])
            rec_nested = MathIREvaluationRecord(
                case_id="stage4_limitation_nested_fraction",
                construction_origin=cases["case_1_nested_fraction"].provenance.origin,  # type: ignore[union-attr]
                tree_construction_success=True,
                source_extraction_success=False,  # PDFParser geometry extraction mis-associated numerator/exponent
                semantic_correctness_represented=True,
                typst_rendering_success=True,
                typst_output=mathir_nested_typst,
                existing_engine_typst=engine_nested_typst,
                qa_issues=tuple(_check_typst_math_fidelity(mathir_nested_typst)),
                notes="MathIR represents nested numerator frac(frac(a, b), c); PDF extraction mis-grouped (a) as exponent.",
            )
            self.assertIs(rec_nested.source_extraction_success, False)
            self.assertTrue(rec_nested.semantic_correctness_represented)
            self.assertEqual(rec_nested.qa_issues, ())

            # Stage 4 Limitation 2: sparse bracketed matrix J = mat(delim: "[", a, , 0; , b, ; 0, , c)
            f04_pdf = _obtain_fixture_pdf(
                "fixture_04_matrices_and_fallback",
                '#set page(width: 595pt, height: 842pt, margin: 72pt)\n#set text(size: 11pt)\n$ J = mat(delim: "[", a, , 0; , b, ; 0, , c) quad (1) $\n',
                td_p,
            )
            ir_04 = PDFParser().extract(str(f04_pdf), td_p / "ext_04", ocr_mode="off")
            eqs_04 = [b for b in ir_04.blocks if b.block_type == "equation"]
            mat_eq = eqs_04[0]
            engine_matrix_typst = str((mat_eq.formatting or {}).get("math_typst") or "")

            # Confirm existing engine does NOT produce a structured mat(delim: "[") matrix
            self.assertNotIn("mat(", engine_matrix_typst)

            mathir_matrix_typst = math_ir_to_typst(cases["case_3_sparse_matrix"])
            rec_matrix = MathIREvaluationRecord(
                case_id="stage4_limitation_sparse_bracket_matrix",
                construction_origin=cases["case_3_sparse_matrix"].provenance.origin,  # type: ignore[union-attr]
                tree_construction_success=True,
                source_extraction_success=False,  # PDFParser geometry flattened matrix without mat(...)
                semantic_correctness_represented=True,
                typst_rendering_success=True,
                typst_output=mathir_matrix_typst,
                existing_engine_typst=engine_matrix_typst,
                qa_issues=tuple(_check_typst_math_fidelity(mathir_matrix_typst)),
                notes="MathIR preserves 3x3 sparse bracketed grid; PDF extraction flattened rows without delimiters.",
            )
            self.assertIs(rec_matrix.source_extraction_success, False)
            self.assertTrue(rec_matrix.semantic_correctness_represented)
            self.assertEqual(rec_matrix.qa_issues, ())

    def test_05_isolation_from_production_modules(self) -> None:
        """Verify MathIR remains completely isolated and unimported by production modules."""
        code = (
            "import sys\n"
            "import processors.mathematics\n"
            "import parsers.pdf\n"
            "import exporters.pdf_exporter\n"
            "assert 'processors.math_ir' not in sys.modules\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_06_lightweight_termux_runtime_and_memory_footprint(self) -> None:
        tracemalloc.start()
        t0 = time.perf_counter()
        cases = build_stage7_evaluation_cases()
        for _ in range(100):
            for expr in cases.values():
                validate_math_ir(expr, strict=True)
                raw = math_ir_to_json(expr)
                rebuilt = math_ir_from_json(raw)
                _ = math_ir_to_typst(rebuilt, validate=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        self.assertLess(elapsed_ms, 5000.0)
        self.assertLess(peak_bytes, 5 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
