"""Phase 4 tests: expanded verified mathematical structure coverage and MathIR-blocked gates."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import pymupdf as fitz

from processors.math_extraction_poc import (
    DecisionOutcome,
    GlyphBox,
    MathRegionCandidate,
    NormalizedPageGeometry,
    PageGeometryMetadata,
    build_expression_for_region,
    extract_math_from_normalized_page,
    extract_math_from_page,
)
from processors.math_ir import (
    AlignedEquationsNode,
    BinaryOpNode,
    DelimitedNode,
    DelimiterKind,
    MatrixDelimiter,
    MatrixNode,
    RelationNode,
    math_ir_from_json,
    math_ir_to_json,
    validate_math_ir,
)
from tests.stage10_reliability.harness import compile_typst_to_png
from tests.stage11_fidelity.harness import STAGE11_REPORT_DIR


def _g(
    gid: str,
    text: str,
    x0: float,
    y0: float = 100.0,
    *,
    w: float = 6.0,
    h: float = 10.0,
    font_size: float = 10.0,
    font_name: str = "NewCMMath-Book",
) -> GlyphBox:
    return GlyphBox(
        glyph_id=gid,
        text=text,
        bbox=(x0, y0, x0 + w, y0 + h),
        baseline_y=y0 + h - 1.5,
        font_size=font_size,
        font_name=font_name,
        page_number=1,
        source_text=text,
    )


def _line_region(rid: str, tokens: list[str]) -> MathRegionCandidate:
    glyphs: list[GlyphBox] = []
    x = 40.0
    for i, ch in enumerate(tokens):
        glyphs.append(_g(f"{rid}_{i}", ch, x))
        x += 8.0
    return MathRegionCandidate(
        region_id=rid,
        page_number=1,
        column_index=0,
        bbox=(40.0, 100.0, x, 110.0),
        glyphs=tuple(glyphs),
        vector_lines=(),
        source_text="".join(tokens),
        is_inline=False,
    )


def _assert_roundtrip(expr) -> None:
    errs = validate_math_ir(expr, strict=False)
    assert not errs, errs
    j = math_ir_to_json(expr)
    rt = math_ir_from_json(j)
    assert rt is not None


class Phase4StructureCoverageTests(unittest.TestCase):
    def test_01_abs_and_norm_delimited_structures_and_roundtrip(self) -> None:
        cases = [
            ("abs_x", ["|", "x", "|"], "abs(x)", DelimiterKind.BAR.value),
            ("abs_diff", ["|", "x", "-", "y", "|"], "abs(x - y)", DelimiterKind.BAR.value),
            ("abs_fx", ["|", "f", "(", "x", ")", "|", "=", "1"], "abs(f(x)) = 1", None),
            ("abs_sum", ["|", "a", "|", "+", "|", "b", "|"], "abs(a) + abs(b)", None),
            ("norm_v", ["\u2016", "v", "\u2016"], "norm(v)", DelimiterKind.DOUBLE_BAR.value),
        ]
        for rid, toks, expected_typst, delim_kind in cases:
            res = build_expression_for_region(_line_region(rid, toks), 10.0, 612.0)
            self.assertEqual(res.outcome, DecisionOutcome.ACCEPTED.value, f"{rid}: {res.uncertainty_reason}")
            self.assertEqual(res.typst_output, expected_typst)
            _assert_roundtrip(res.expression)
            if delim_kind is not None:
                self.assertIsInstance(res.expression.root, DelimitedNode)
                self.assertEqual(res.expression.root.kind, delim_kind)

    def test_02_determinant_bar_matrix_and_aligned_relations(self) -> None:
        # 2x2 determinant matrix with tall '|' delimiters
        mat_glyphs = [
            _g("lb", "|", 100.0, 100.0, w=3.0, h=30.0),
            _g("a11", "a", 110.0, 102.0),
            _g("a12", "b", 128.0, 102.0),
            _g("a21", "c", 110.0, 120.0),
            _g("a22", "d", 128.0, 120.0),
            _g("rb", "|", 138.0, 100.0, w=3.0, h=30.0),
        ]
        meta = PageGeometryMetadata(
            page_number=1,
            rotation=0,
            mediabox=(0.0, 0.0, 612.0, 792.0),
            cropbox=(0.0, 0.0, 612.0, 792.0),
            page_rect=(0.0, 0.0, 612.0, 792.0),
            cropbox_offset=(0.0, 0.0),
            normalized_angle=0,
            body_font_size=10.0,
        )
        mres = extract_math_from_normalized_page(NormalizedPageGeometry(meta, tuple(mat_glyphs), ()))
        self.assertEqual(len(mres.regions), 1)
        self.assertEqual(mres.regions[0].outcome, DecisionOutcome.ACCEPTED.value)
        self.assertIsInstance(mres.regions[0].expression.root, MatrixNode)
        self.assertEqual(mres.regions[0].expression.root.delim, MatrixDelimiter.BAR.value)
        _assert_roundtrip(mres.regions[0].expression)

        # Multi-line aligned relations
        al_glyphs = [
            _g("l1_x", "x", 100.0, 200.0),
            _g("l1_eq", "=", 112.0, 200.0),
            _g("l1_1", "1", 124.0, 200.0),
            _g("l2_y", "y", 100.0, 215.0),
            _g("l2_le", "\u2264", 112.0, 215.0),
            _g("l2_2", "2", 124.0, 215.0),
        ]
        al_reg = MathRegionCandidate(
            region_id="al_1",
            page_number=1,
            column_index=0,
            bbox=(100.0, 200.0, 130.0, 225.0),
            glyphs=tuple(al_glyphs),
            vector_lines=(),
            source_text="x=1;y<=2",
            is_inline=False,
        )
        ares = build_expression_for_region(al_reg, 10.0, 612.0)
        self.assertEqual(ares.outcome, DecisionOutcome.ACCEPTED.value)
        self.assertIsInstance(ares.expression.root, AlignedEquationsNode)
        self.assertEqual(len(ares.expression.root.lines), 2)
        _assert_roundtrip(ares.expression)

    def test_03_ambiguous_bars_and_doc_mc_2018_abs_x(self) -> None:
        for rid, bad_toks in (
            ("odd_bar", ["|", "a", "|", "b", "|"]),
            ("empty_bar", ["|", "|"]),
            ("nested_bar", ["|", "|", "x", "|", "-", "1", "|"]),
        ):
            res = build_expression_for_region(_line_region(rid, bad_toks), 10.0, 612.0)
            self.assertEqual(res.outcome, DecisionOutcome.AMBIGUOUS.value, f"{rid} unexpectedly {res.outcome}")
            self.assertIsNone(res.expression)

        mc_pdf = Path("/storage/emulated/0/Download/The Matrix Calculus You Need For Deep Learning.pdf")
        if mc_pdf.exists():
            with fitz.open(str(mc_pdf)) as doc:
                p8 = extract_math_from_page(doc[7], page_number=8)
                abs_hits = [r for r in p8.regions if r.outcome == DecisionOutcome.ACCEPTED.value and "abs(" in (r.typst_output or "")]
                self.assertGreaterEqual(len(abs_hits), 1, "Expected n = abs(...) on doc_mc_2018 p.8")

    def test_04_blocked_math_ir_structures_stay_safely_rejected(self) -> None:
        blocked = [
            ("radical", ["\u221a", "x"]),
            ("summation", ["\u2211", "x"]),
            ("integral", ["\u222b", "f"]),
            ("accent_hat", ["\u0177"]),
            ("ellipsis", [".", ".", "."]),
        ]
        for rid, toks in blocked:
            res = build_expression_for_region(_line_region(rid, toks), 10.0, 612.0)
            self.assertEqual(res.outcome, DecisionOutcome.UNSUPPORTED_STRUCTURE.value)
            self.assertIsNone(res.expression)
            self.assertEqual(res.source_text, "".join(toks))


if __name__ == "__main__":
    unittest.main()
