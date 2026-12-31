"""Stage 8 comprehensive regression & evaluation test suite for 2D PDF math extraction PoC."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import time
import tracemalloc
import unittest
from pathlib import Path
from unittest import mock

from processors.math_ir import (
    AlignedEquationsNode,
    BinaryOp,
    BinaryOpNode,
    ConstructionOrigin,
    DelimitedNode,
    DelimiterKind,
    FractionNode,
    FunctionAppNode,
    IntervalNode,
    MatrixDelimiter,
    MatrixNode,
    NumberNode,
    RelationNode,
    RelationOp,
    ScriptNode,
    SymbolNode,
    SymbolStyle,
    compute_math_ir_hash,
    math_ir_from_json,
    math_ir_to_json,
    math_ir_to_typst,
    validate_math_ir,
)
from processors.math_extraction_poc import (
    DecisionOutcome,
    GlyphBox,
    VectorLine,
    detect_fraction_candidates,
    detect_math_regions,
    extract_math_from_normalized_page,
    extract_math_from_pdf,
    normalize_page_geometry,
)
from processors.math_extraction_poc.evaluator import run_stage8_evaluation, strip_provenance


_HAS_TYPST = shutil.which("typst") is not None


def _g(
    gid: str,
    text: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    baseline_y: float | None = None,
    font_size: float = 11.0,
    font_name: str = "NewCMMath-Book",
    font_flags: int = 0,
    reading_order: int = 0,
    line_dir: tuple[float, float] = (1.0, 0.0),
) -> GlyphBox:
    return GlyphBox(
        glyph_id=gid,
        text=text,
        bbox=(x0, y0, x1, y1),
        baseline_y=baseline_y if baseline_y is not None else (y1 - 2.0),
        font_size=font_size,
        font_name=font_name,
        font_flags=font_flags,
        page_number=1,
        reading_order=reading_order,
        line_dir=line_dir,
        source_text=text,
    )


def _vl(
    lid: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    stroke_width: float = 0.55,
    orientation: str = "horizontal",
) -> VectorLine:
    return VectorLine(
        line_id=lid,
        bbox=(x0, y0, x1, y1),
        stroke_width=stroke_width,
        page_number=1,
        orientation=orientation,
    )


class TestMathExtractionPoC(unittest.TestCase):
    """Test geometry normalization, structural detectors, MathIR ASTs, isolation, and performance."""

    def test_01_geometry_coordinate_normalization_rotation_cropbox_and_reading_order(self) -> None:
        # 1. Rotated 90 deg CW text stream (`dir = (0, 1)`) with out-of-order reading_order indices
        raw_glyphs = [
            _g("g_den", "b", 120.0, 210.0, 130.0, 218.0, reading_order=5, line_dir=(0.0, 1.0)),
            _g("g_num", "a", 136.0, 210.0, 146.0, 218.0, reading_order=1, line_dir=(0.0, 1.0)),
        ]
        raw_lines = [
            _vl("vl_bar", 133.0, 208.0, 133.0, 220.0, stroke_width=0.55, orientation="vertical")
        ]
        norm = normalize_page_geometry(
            raw_glyphs,
            raw_lines,
            page_number=1,
            rotation=90,
            mediabox=(0.0, 0.0, 650.0, 900.0),
            cropbox=(50.0, 60.0, 600.0, 840.0),
            page_rect=(0.0, 0.0, 780.0, 550.0),
        )
        self.assertEqual(norm.dropped_glyph_count, 0)
        self.assertEqual(norm.metadata.cropbox_offset, (50.0, 60.0))
        self.assertEqual(norm.vector_lines[0].orientation, "horizontal")
        res = extract_math_from_normalized_page(norm)
        self.assertEqual(len(res.regions), 1)
        self.assertEqual(res.regions[0].outcome, DecisionOutcome.ACCEPTED.value)
        self.assertEqual(res.regions[0].typst_output, "frac(a, b)")

        # 2. Test 270 deg CCW (`dir = (0, -1)`) and 180 deg (`dir = (-1, 0)`) normalization
        rot270_glyphs = [
            _g("r0", "x", 300.0, 200.0, 310.0, 210.0, line_dir=(0.0, -1.0)),
            _g("r1", "=", 300.0, 185.0, 310.0, 195.0, line_dir=(0.0, -1.0)),
            _g("r2", "1", 300.0, 170.0, 310.0, 180.0, line_dir=(0.0, -1.0)),
        ]
        res270 = extract_math_from_normalized_page(normalize_page_geometry(rot270_glyphs, []))
        self.assertEqual(res270.regions[0].typst_output, "x = 1")

        rot180_glyphs = [
            _g("u0", "y", 400.0, 300.0, 408.0, 311.0, line_dir=(-1.0, 0.0)),
            _g("u1", "=", 385.0, 300.0, 395.0, 311.0, line_dir=(-1.0, 0.0)),
            _g("u2", "2", 370.0, 300.0, 378.0, 311.0, line_dir=(-1.0, 0.0)),
        ]
        res180 = extract_math_from_normalized_page(normalize_page_geometry(rot180_glyphs, []))
        self.assertEqual(res180.regions[0].typst_output, "y = 2")

    def test_02_fraction_bar_detection_nested_hierarchy_and_association_discrimination(self) -> None:
        # 1. Decorative wide page rule + incomplete bar without denominator are rejected
        dec_glyphs = [
            _g("ga", "a", 100.0, 90.0, 106.0, 100.0),
            _g("gb", "b", 100.0, 105.0, 106.0, 115.0),
        ]
        bars = [
            _vl("vl_page_rule", 50.0, 50.0, 540.0, 50.0),   # too wide -> ignored by bar filter
            _vl("vl_valid", 98.0, 102.5, 108.0, 102.5),
            _vl("vl_orphan", 200.0, 102.5, 220.0, 102.5),  # empty num & den -> rejected
        ]
        cands, decs = detect_fraction_candidates(dec_glyphs, bars, 11.0, 595.0)
        self.assertEqual(len(cands), 1)
        self.assertEqual(cands[0].bar.line_id, "vl_valid")
        self.assertTrue(any(d.outcome == DecisionOutcome.REJECTED.value and d.uncertainty_reason == "missing_fraction_numerator" for d in decs))

        # 2. Geometric discrimination: frac(frac(a, b), c) vs frac(a, frac(b, c)) vs (frac(b, c))^a
        # Case A: ((a/b)/c)
        g_left = [
            _g("a", "a", 102.0, 80.0, 108.0, 88.0, font_size=8.0),
            _g("b", "b", 102.0, 92.0, 108.0, 100.0, font_size=8.0),
            _g("c", "c", 102.0, 106.0, 108.0, 116.0, font_size=11.0),
        ]
        l_left = [
            _vl("b_inner", 101.5, 90.0, 108.5, 90.0),
            _vl("b_outer", 100.0, 103.0, 110.0, 103.0),
        ]
        res_a = extract_math_from_normalized_page(normalize_page_geometry(g_left, l_left))
        self.assertEqual(res_a.regions[0].typst_output, "frac(frac(a, b), c)")

        # Case B: (a/(b/c))
        g_right = [
            _g("a", "a", 102.0, 78.0, 108.0, 88.0, font_size=11.0),
            _g("b", "b", 102.0, 94.0, 108.0, 102.0, font_size=8.0),
            _g("c", "c", 102.0, 106.0, 108.0, 114.0, font_size=8.0),
        ]
        l_right = [
            _vl("b_outer", 100.0, 91.0, 110.0, 91.0),
            _vl("b_inner", 101.5, 104.0, 108.5, 104.0),
        ]
        res_b = extract_math_from_normalized_page(normalize_page_geometry(g_right, l_right))
        self.assertEqual(res_b.regions[0].typst_output, "frac(a, frac(b, c))")

        # Case C: (frac(b, c))^a (superscript `a` to the right of bar)
        g_pow = [
            _g("b", "b", 102.0, 86.0, 108.0, 96.0, font_size=11.0),
            _g("c", "c", 102.0, 101.0, 108.0, 111.0, font_size=11.0),
            _g("a", "a", 111.5, 84.0, 116.5, 92.0, baseline_y=90.5, font_size=7.7),
        ]
        l_pow = [_vl("b_main", 100.5, 98.5, 109.5, 98.5)]
        res_c = extract_math_from_normalized_page(normalize_page_geometry(g_pow, l_pow))
        self.assertEqual(res_c.regions[0].typst_output, "(frac(b, c))^a")
        self.assertEqual(len({res_a.regions[0].typst_output, res_b.regions[0].typst_output, res_c.regions[0].typst_output}), 3)

    def test_03_superscript_subscript_grouping_and_bold_vector_distinction(self) -> None:
        # Compare J_w (italic scalar) vs J_(bold(w)) (bold vector) in geometric coordinates
        glyphs = [
            _g("J1", "J", 100.0, 100.0, 107.0, 111.0, baseline_y=109.0, font_size=11.0),
            _g("w1", "w", 107.2, 104.0, 113.0, 112.0, baseline_y=111.2, font_size=7.7),
            _g("ne", "≠", 117.0, 100.0, 125.0, 111.0, baseline_y=109.0, font_size=11.0),
            _g("J2", "J", 129.0, 100.0, 136.0, 111.0, baseline_y=109.0, font_size=11.0),
            _g("w2", "\U0001d430", 136.2, 104.0, 142.0, 112.0, baseline_y=111.2, font_size=7.7),  # bold math w
        ]
        res = extract_math_from_normalized_page(normalize_page_geometry(glyphs, []))
        self.assertEqual(len(res.regions), 1)
        self.assertEqual(res.regions[0].typst_output, "J_w != J_(bold(w))")
        rel = res.regions[0].expression.root  # type: ignore[union-attr]
        assert isinstance(rel, RelationNode)
        self.assertEqual(rel.op, RelationOp.NE.value)
        assert isinstance(rel.left, ScriptNode) and isinstance(rel.right, ScriptNode)
        assert isinstance(rel.left.subscript, SymbolNode) and isinstance(rel.right.subscript, SymbolNode)
        self.assertEqual(rel.left.subscript.style, SymbolStyle.ITALIC.value)
        self.assertEqual(rel.right.subscript.style, SymbolStyle.BOLD.value)

    def test_04_matrix_delimiters_empty_cells_and_jagged_rejection(self) -> None:
        # 1. Delimiter variants (bracket, paren, brace, bar, double_bar, none) from synthetic PDFs or geometry
        for open_ch, close_ch, expected_delim, expected_typ in [
            ("[", "]", MatrixDelimiter.BRACKET.value, 'mat(delim: "[", 1, 2; 3, 4)'),
            ("(", ")", MatrixDelimiter.PAREN.value, "mat(1, 2; 3, 4)"),
            ("{", "}", MatrixDelimiter.BRACE.value, 'mat(delim: "{", 1, 2; 3, 4)'),
            ("|", "|", MatrixDelimiter.BAR.value, 'mat(delim: "|", 1, 2; 3, 4)'),
            ("‖", "‖", MatrixDelimiter.DOUBLE_BAR.value, 'mat(delim: "||", 1, 2; 3, 4)'),
        ]:
            glyphs = [
                _g("op", open_ch, 90.0, 90.0, 95.0, 120.0, baseline_y=115.0),
                _g("r0c0", "1", 100.0, 92.0, 106.0, 102.0, baseline_y=100.0),
                _g("r0c1", "2", 118.0, 92.0, 124.0, 102.0, baseline_y=100.0),
                _g("r1c0", "3", 100.0, 108.0, 106.0, 118.0, baseline_y=116.0),
                _g("r1c1", "4", 118.0, 108.0, 124.0, 118.0, baseline_y=116.0),
                _g("cl", close_ch, 128.0, 90.0, 133.0, 120.0, baseline_y=115.0),
            ]
            res = extract_math_from_normalized_page(normalize_page_geometry(glyphs, []))
            self.assertEqual(res.regions[0].outcome, DecisionOutcome.ACCEPTED.value)
            mat = res.regions[0].expression.root  # type: ignore[union-attr]
            assert isinstance(mat, MatrixNode)
            self.assertEqual(mat.delim, expected_delim)
            self.assertEqual(res.regions[0].typst_output, expected_typ)

        # Delimiter-free 2x2 grid
        no_delim_glyphs = [
            _g("n00", "1", 100.0, 92.0, 106.0, 102.0, baseline_y=100.0),
            _g("n01", "2", 118.0, 92.0, 124.0, 102.0, baseline_y=100.0),
            _g("n10", "3", 100.0, 108.0, 106.0, 118.0, baseline_y=116.0),
            _g("n11", "4", 118.0, 108.0, 124.0, 118.0, baseline_y=116.0),
        ]
        res_none = extract_math_from_normalized_page(normalize_page_geometry(no_delim_glyphs, []))
        self.assertEqual(res_none.regions[0].typst_output, "mat(delim: #none, 1, 2; 3, 4)")

        # 2. Ambiguous matrix cell spanning across column boundaries -> rejected/flagged AMBIGUOUS
        ambig_glyphs = [
            _g("op", "[", 90.0, 90.0, 95.0, 120.0, baseline_y=115.0),
            _g("c00", "a", 100.0, 92.0, 106.0, 102.0, baseline_y=100.0),
            _g("c01", "b", 122.0, 92.0, 128.0, 102.0, baseline_y=100.0),
            _g("c1_wide", "xy", 102.0, 108.0, 126.0, 118.0, baseline_y=116.0),  # spans col 0 & col 1!
            _g("cl", "]", 132.0, 90.0, 137.0, 120.0, baseline_y=115.0),
        ]
        res_ambig = extract_math_from_normalized_page(normalize_page_geometry(ambig_glyphs, []))
        self.assertEqual(res_ambig.regions[0].outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertIsNone(res_ambig.regions[0].expression)
        self.assertIn(
            res_ambig.regions[0].uncertainty_reason,
            ("ambiguous_cell_column_alignment", "multiple_cells_same_grid_slot"),
        )

    def test_05_interval_endpoints_vs_function_calls_and_ambiguous_pair(self) -> None:
        # All 4 interval types under set context vs f(0, 1) function application
        for expr_txt, expected_lc, expected_rc, expected_typ in [
            ("x∈[0,1)", True, False, "x in [0, 1)"),
            ("x∈(0,1]", False, True, "x in (0, 1]"),
            ("x∈[0,1]", True, True, "x in [0, 1]"),
            ("x∈(0,1)", False, False, "x in (0, 1)"),
        ]:
            glyphs = [
                _g(f"g{i}", ch, 100.0 + i * 8.0, 100.0, 106.0 + i * 8.0, 111.0, baseline_y=109.0)
                for i, ch in enumerate(expr_txt)
            ]
            res = extract_math_from_normalized_page(normalize_page_geometry(glyphs, []))
            self.assertEqual(res.regions[0].outcome, DecisionOutcome.ACCEPTED.value)
            self.assertEqual(res.regions[0].typst_output, expected_typ)
            rel = res.regions[0].expression.root  # type: ignore[union-attr]
            assert isinstance(rel, RelationNode) and isinstance(rel.right, IntervalNode)
            self.assertEqual(rel.right.left_closed, expected_lc)
            self.assertEqual(rel.right.right_closed, expected_rc)

        # Function application f(0, 1) must NOT be treated as an interval
        fn_glyphs = [
            _g(f"f{i}", ch, 100.0 + i * 8.0, 100.0, 106.0 + i * 8.0, 111.0, baseline_y=109.0)
            for i, ch in enumerate("f(0,1)")
        ]
        res_fn = extract_math_from_normalized_page(normalize_page_geometry(fn_glyphs, []))
        self.assertEqual(res_fn.regions[0].typst_output, "f(0, 1)")
        self.assertIsInstance(res_fn.regions[0].expression.root, FunctionAppNode)  # type: ignore[union-attr]

        # Standalone `(0, 1)` with no set context & no callee is explicitly flagged AMBIGUOUS
        ambig_iv = [
            _g(f"a{i}", ch, 100.0 + i * 8.0, 100.0, 106.0 + i * 8.0, 111.0, baseline_y=109.0)
            for i, ch in enumerate("(0,1)")
        ]
        res_pair = extract_math_from_normalized_page(normalize_page_geometry(ambig_iv, []))
        self.assertEqual(res_pair.regions[0].outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(res_pair.regions[0].uncertainty_reason, "ambiguous_parenthesized_pair_vs_open_interval")

    def test_06_function_composition_and_ambiguous_delimiters(self) -> None:
        expr = "(f∘g)(x)=f(g(x))"
        glyphs = [
            _g(f"c{i}", ch, 100.0 + i * 8.0, 100.0, 106.0 + i * 8.0, 111.0, baseline_y=109.0)
            for i, ch in enumerate(expr)
        ]
        res = extract_math_from_normalized_page(normalize_page_geometry(glyphs, []))
        self.assertEqual(res.regions[0].typst_output, "(f circle.small g)(x) = f(g(x))")

        # Unmatched opening brace reported honestly as AMBIGUOUS without dropping source text
        bad_glyphs = [
            _g(f"u{i}", ch, 100.0 + i * 8.0, 100.0, 106.0 + i * 8.0, 111.0, baseline_y=109.0)
            for i, ch in enumerate("S={a+b")
        ]
        res_bad = extract_math_from_normalized_page(normalize_page_geometry(bad_glyphs, []))
        self.assertEqual(res_bad.regions[0].outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(res_bad.regions[0].uncertainty_reason, "unmatched_delimiter")
        self.assertEqual(res_bad.regions[0].source_text, "S={a+b")

    def test_07_provenance_validation_and_deterministic_serialization(self) -> None:
        stage4_f02 = Path("workspace/reports/stage4_math_regression/fixture_02_fractions_nested/source.pdf")
        if not stage4_f02.exists():
            self.skipTest("Stage 4 fixture_02 PDF not present locally")
        pages_1 = extract_math_from_pdf(stage4_f02)
        pages_2 = extract_math_from_pdf(stage4_f02)
        self.assertEqual(len(pages_1), 1)
        self.assertEqual(len(pages_1[0].regions), 2)

        for r1, r2 in zip(pages_1[0].regions, pages_2[0].regions):
            assert r1.expression is not None and r2.expression is not None
            self.assertEqual(validate_math_ir(r1.expression), [])
            self.assertEqual(r1.expression.provenance.source_page, 1)  # type: ignore[union-attr]
            self.assertEqual(r1.expression.provenance.origin, ConstructionOrigin.GEOMETRY_EXTRACTED.value)  # type: ignore[union-attr]
            self.assertIsNotNone(r1.expression.provenance.bbox)  # type: ignore[union-attr]
            self.assertTrue(bool(r1.expression.provenance.source_text))  # type: ignore[union-attr]

            j1 = math_ir_to_json(r1.expression)
            j2 = math_ir_to_json(r2.expression)
            self.assertEqual(j1, j2)
            self.assertEqual(compute_math_ir_hash(r1.expression), compute_math_ir_hash(r2.expression))
            self.assertEqual(math_ir_from_json(j1), r1.expression)

        # Verify nested fraction + sparse matrix from actual Stage 4 PDFs
        nested_expr = pages_1[0].regions[1].expression
        assert nested_expr is not None
        self.assertEqual(pages_1[0].regions[1].typst_output, "z = frac(frac(a, b), c) quad (2)")
        assert isinstance(nested_expr.root, RelationNode) and isinstance(nested_expr.root.right, FractionNode)
        self.assertIsInstance(nested_expr.root.right.numerator, FractionNode)

        stage4_f04 = Path("workspace/reports/stage4_math_regression/fixture_04_matrices_and_fallback/source.pdf")
        if stage4_f04.exists():
            p04 = extract_math_from_pdf(stage4_f04)[0]
            mat_reg = p04.regions[0]
            self.assertEqual(mat_reg.typst_output, 'J = mat(delim: "[", a, , 0; , b, ; 0, , c) quad (1)')
            assert mat_reg.expression is not None
            mat_node = mat_reg.expression.root.right  # type: ignore[union-attr]
            assert isinstance(mat_node, MatrixNode)
            self.assertEqual(mat_node.delim, MatrixDelimiter.BRACKET.value)
            empty_slots = {
                (r_i, c_i)
                for r_i, row in enumerate(mat_node.rows)
                for c_i, cell in enumerate(row.cells)
                if cell.is_empty
            }
            self.assertEqual(empty_slots, {(0, 1), (1, 0), (1, 2), (2, 1)})

    def test_08_full_evaluation_dataset_and_stage4_comparison(self) -> None:
        report = run_stage8_evaluation()
        totals = report["totals"]
        # Verify all 10 fixture groups achieved zero silent drops/errors and full exact structure match
        self.assertGreaterEqual(totals["total_evaluated_expressions"], 20)
        self.assertEqual(totals["exact_structure_matches"], totals["total_evaluated_expressions"])
        self.assertEqual(totals["false_fraction_detections"], 0)
        self.assertEqual(totals["missed_fraction_detections"], 0)
        self.assertEqual(totals["incorrect_num_den_associations"], 0)
        self.assertEqual(totals["false_script_associations"], 0)
        self.assertEqual(totals["matrix_row_col_errors"], 0)
        self.assertEqual(totals["incorrect_empty_cell_inference"], 0)
        self.assertEqual(totals["delimiter_mismatches"], 0)
        self.assertEqual(totals["false_equation_merges"], 0)
        self.assertEqual(totals["false_equation_splits"], 0)
        # Stage 4 fixture_05 single-line double '=' must stay explicitly reported as AMBIGUOUS
        self.assertEqual(totals["ambiguous_cases"], 1)

        # Also verify the CI Typst-compiled fallback path (when workspace/reports/stage4_math_regression is absent)
        if _HAS_TYPST:
            orig_exists = Path.exists

            def _no_stage4_dir(self_path: Path) -> bool:
                if "stage4_math_regression" in str(self_path):
                    return False
                return orig_exists(self_path)

            with mock.patch.object(Path, "exists", _no_stage4_dir):
                fb_report = run_stage8_evaluation()
            fb_totals = fb_report["totals"]
            self.assertGreaterEqual(fb_totals["total_evaluated_expressions"], 20)
            self.assertEqual(fb_totals["exact_structure_matches"], fb_totals["total_evaluated_expressions"])

    def test_09_isolation_from_production_and_math_ir(self) -> None:
        code = (
            "import sys\n"
            "import processors.mathematics\n"
            "import processors.math_ir\n"
            "import parsers.pdf\n"
            "import exporters.pdf_exporter\n"
            "assert 'processors.math_extraction_poc' not in sys.modules\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_10_realistic_dense_page_performance_and_memory_budget(self) -> None:
        # Construct ~1,600 glyphs across 40 multi-word prose lines + 2 structured display equations
        glyphs: list[GlyphBox] = []
        lines: list[VectorLine] = []
        seq = 0
        sample_words = ("calculus", "matrix", "gradient", "vector", "theorem", "derive", "normal", "system")
        for row in range(40):
            y0 = 60.0 + row * 17.5
            x_cur = 72.0
            for w_i in range(6):
                word = sample_words[(row + w_i) % len(sample_words)]
                for ch in word:
                    glyphs.append(
                        _g(
                            f"d_{seq}",
                            ch,
                            x_cur,
                            y0,
                            x_cur + 5.8,
                            y0 + 10.5,
                            baseline_y=y0 + 8.5,
                            font_size=10.5,
                            font_name="LibertinusSerif-Regular",
                            reading_order=seq,
                        )
                    )
                    x_cur += 5.9
                    seq += 1
                x_cur += 5.0  # word space > space_gap
        # Add 2 display fraction equations cleanly below prose
        for eq_i in range(2):
            base_y = 775.0 + eq_i * 34.0
            glyphs.append(_g(f"eq_{eq_i}_y", "y", 250.0, base_y, 256.0, base_y + 11.0, reading_order=seq)); seq += 1
            glyphs.append(_g(f"eq_{eq_i}_e", "=", 260.0, base_y, 268.0, base_y + 11.0, reading_order=seq)); seq += 1
            glyphs.append(_g(f"eq_{eq_i}_a", "a", 274.0, base_y - 6.0, 280.0, base_y + 2.0, font_size=8.0, reading_order=seq)); seq += 1
            glyphs.append(_g(f"eq_{eq_i}_b", "b", 274.0, base_y + 6.0, 280.0, base_y + 14.0, font_size=8.0, reading_order=seq)); seq += 1
            lines.append(_vl(f"eq_{eq_i}_bar", 273.0, base_y + 4.0, 281.0, base_y + 4.0))

        self.assertGreaterEqual(len(glyphs), 1440)
        tracemalloc.start()
        t0 = time.perf_counter()
        norm = normalize_page_geometry(glyphs, lines, page_number=1)
        res = extract_math_from_normalized_page(norm)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        self.assertEqual(len(res.regions), 2)
        self.assertEqual(res.regions[0].typst_output, "y = frac(a, b)")
        self.assertLess(elapsed_ms, 5000.0)
        self.assertLess(peak_bytes, 25 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
