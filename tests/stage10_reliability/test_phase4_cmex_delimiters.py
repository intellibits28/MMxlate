"""Phase 4 tests: conservative font-verified CMEX10 multi-piece stack & paired delimiter assembly."""

from __future__ import annotations

import unittest
from pathlib import Path

import pymupdf as fitz

from processors.math_extraction_poc import (
    DecisionOutcome,
    GlyphBox,
    MathRegionCandidate,
    NormalizedPageGeometry,
    PageGeometryMetadata,
    assemble_cmex_delimiters,
    build_expression_for_region,
    extract_math_from_normalized_page,
    extract_math_from_page,
    is_cmex10_font,
)
from processors.math_ir import MatrixNode


def _g(
    gid: str,
    text: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    font_name: str = "HBIGSG+CMEX10",
    font_size: float = 10.9,
) -> GlyphBox:
    return GlyphBox(
        glyph_id=gid,
        text=text,
        bbox=(x0, y0, x1, y1),
        baseline_y=y1 - 1.0,
        font_size=font_size,
        font_name=font_name,
        page_number=1,
        source_text=text,
    )


def _norm_page(glyphs: list[GlyphBox]) -> NormalizedPageGeometry:
    meta = PageGeometryMetadata(
        page_number=1,
        rotation=0,
        mediabox=(0.0, 0.0, 612.0, 792.0),
        cropbox=(0.0, 0.0, 612.0, 792.0),
        page_rect=(0.0, 0.0, 612.0, 792.0),
        cropbox_offset=(0.0, 0.0),
        normalized_angle=0,
        body_font_size=10.9,
    )
    return NormalizedPageGeometry(metadata=meta, glyphs=tuple(glyphs), vector_lines=())


class Phase4CmexDelimitersTests(unittest.TestCase):
    def test_01_complete_cmex10_bracket_stacks_assemble_and_build_matrix(self) -> None:
        glyphs = [
            # Left [ stack at x=100
            _g("l_top", "\uf8ee", 100.0, 100.0, 105.0, 118.0),
            _g("l_ext", "\uf8ef", 100.0, 117.0, 105.0, 128.0),
            _g("l_bot", "\uf8f0", 100.0, 127.0, 105.0, 145.0),
            # 2x2 matrix cells
            _g("a11", "1", 112.0, 106.0, 118.0, 116.0, font_name="CMR10"),
            _g("a12", "0", 132.0, 106.0, 138.0, 116.0, font_name="CMR10"),
            _g("a21", "0", 112.0, 128.0, 118.0, 138.0, font_name="CMR10"),
            _g("a22", "1", 132.0, 128.0, 138.0, 138.0, font_name="CMR10"),
            # Right ] stack at x=145
            _g("r_top", "\uf8f9", 145.0, 100.0, 150.0, 118.0),
            _g("r_ext", "\uf8fa", 145.0, 117.0, 150.0, 128.0),
            _g("r_bot", "\uf8fb", 145.0, 127.0, 150.0, 145.0),
        ]
        res = extract_math_from_normalized_page(_norm_page(glyphs))
        self.assertEqual(len(res.regions), 1)
        reg = res.regions[0]
        self.assertEqual(reg.outcome, DecisionOutcome.ACCEPTED.value)
        self.assertIsInstance(reg.expression.root, MatrixNode)
        self.assertIn('delim: "["', reg.typst_output or "")
        cmex_decs = [d for d in reg.decisions if d.candidate_type == "cmex_delimiter"]
        self.assertEqual(len(cmex_decs), 2)
        self.assertTrue(all(d.outcome == DecisionOutcome.ACCEPTED.value for d in cmex_decs))

    def test_02_incomplete_stack_missing_bottom_rejected(self) -> None:
        glyphs = [
            _g("l_top", "\uf8ee", 100.0, 100.0, 105.0, 118.0),
            _g("l_ext", "\uf8ef", 100.0, 117.0, 105.0, 128.0),
            _g("a11", "x", 112.0, 110.0, 118.0, 120.0, font_name="CMMI10"),
        ]
        assembled, decs = assemble_cmex_delimiters(glyphs, 10.9)
        self.assertEqual(len(assembled), 3)
        self.assertEqual(decs[0].outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(decs[0].uncertainty_reason, "incomplete_cmex_stack")
        res = extract_math_from_normalized_page(_norm_page(glyphs))
        self.assertTrue(all(r.outcome != DecisionOutcome.ACCEPTED.value for r in res.regions))

    def test_03_orphan_extender_rejected(self) -> None:
        glyphs = [
            _g("ext", "\uf8ef", 100.0, 117.0, 105.0, 128.0),
            _g("x", "x", 112.0, 117.0, 118.0, 127.0, font_name="CMMI10"),
        ]
        assembled, decs = assemble_cmex_delimiters(glyphs, 10.9)
        self.assertEqual(len(assembled), 2)
        self.assertEqual(decs[0].uncertainty_reason, "orphan_cmex_extender")
        res = extract_math_from_normalized_page(_norm_page(glyphs))
        self.assertEqual(res.regions[0].outcome, DecisionOutcome.UNSUPPORTED_STRUCTURE.value)

    def test_04_misaligned_x_coordinates_rejected(self) -> None:
        glyphs = [
            _g("l_top", "\uf8ee", 100.0, 100.0, 105.0, 118.0),
            _g("l_bot", "\uf8f0", 112.0, 118.0, 117.0, 136.0),
        ]
        assembled, decs = assemble_cmex_delimiters(glyphs, 10.9)
        self.assertEqual(len(assembled), 2)
        self.assertTrue(all(d.outcome == DecisionOutcome.AMBIGUOUS.value for d in decs))
        res = extract_math_from_normalized_page(_norm_page(glyphs))
        self.assertTrue(all(r.outcome != DecisionOutcome.ACCEPTED.value for r in res.regions))

    def test_05_mixed_delimiter_kinds_rejected(self) -> None:
        glyphs = [
            _g("l_top", "\uf8ee", 100.0, 100.0, 105.0, 118.0),  # left bracket top
            _g("r_bot", "\uf8fb", 100.0, 117.0, 105.0, 135.0),  # right bracket bottom
        ]
        assembled, decs = assemble_cmex_delimiters(glyphs, 10.9)
        self.assertEqual(len(assembled), 2)
        self.assertEqual(decs[0].uncertainty_reason, "mixed_cmex_stack_delimiters")
        res = extract_math_from_normalized_page(_norm_page(glyphs))
        self.assertTrue(all(r.outcome != DecisionOutcome.ACCEPTED.value for r in res.regions))

    def test_06_non_cmex_font_pua_stack_never_assembled(self) -> None:
        self.assertFalse(is_cmex10_font("Times-Roman"))
        self.assertTrue(is_cmex10_font("HBIGSG+CMEX10"))
        glyphs = [
            _g("l_top", "\uf8ee", 100.0, 100.0, 105.0, 118.0, font_name="Times-Roman"),
            _g("l_bot", "\uf8f0", 100.0, 117.0, 105.0, 135.0, font_name="Times-Roman"),
        ]
        assembled, decs = assemble_cmex_delimiters(glyphs, 10.9)
        self.assertEqual(len(assembled), 2)
        self.assertEqual(decs, [])
        res = extract_math_from_normalized_page(_norm_page(glyphs))
        self.assertEqual(res.regions[0].outcome, DecisionOutcome.UNSUPPORTED_STRUCTURE.value)

    def test_07_paired_cmex_tall_parens_assembled(self) -> None:
        glyphs = [
            _g("op", "\x12", 100.0, 100.0, 105.0, 122.0),
            _g("x", "x", 108.0, 106.0, 114.0, 116.0, font_name="CMMI10"),
            _g("p", "+", 116.0, 106.0, 122.0, 116.0, font_name="CMR10"),
            _g("y", "y", 124.0, 106.0, 130.0, 116.0, font_name="CMMI10"),
            _g("cl", "\x13", 132.0, 100.0, 137.0, 122.0),
        ]
        reg = MathRegionCandidate(
            region_id="reg_pair",
            page_number=1,
            column_index=0,
            bbox=(100.0, 100.0, 137.0, 122.0),
            glyphs=tuple(glyphs),
            vector_lines=(),
            source_text="\x12x+y\x13",
            is_inline=False,
        )
        res = build_expression_for_region(reg, 10.9, 612.0)
        self.assertEqual(res.outcome, DecisionOutcome.ACCEPTED.value)
        self.assertEqual(res.typst_output, "(x + y)")

    def test_08_unpaired_cmex_tall_paren_rejected(self) -> None:
        glyphs = [
            _g("op", "\x12", 100.0, 100.0, 105.0, 122.0),
            _g("x", "x", 108.0, 106.0, 114.0, 116.0, font_name="CMMI10"),
        ]
        reg = MathRegionCandidate(
            region_id="reg_unp",
            page_number=1,
            column_index=0,
            bbox=(100.0, 100.0, 114.0, 122.0),
            glyphs=tuple(glyphs),
            vector_lines=(),
            source_text="\x12x",
            is_inline=False,
        )
        res = build_expression_for_region(reg, 10.9, 612.0)
        self.assertEqual(res.outcome, DecisionOutcome.UNSUPPORTED_STRUCTURE.value)
        self.assertEqual(res.uncertainty_reason, "control_character_glyph")
        self.assertTrue(
            any(d.candidate_type == "cmex_delimiter" and d.uncertainty_reason == "unpaired_cmex_tall_delimiter" for d in res.decisions)
        )

    def test_09_real_pdf_doc_mc_2018_cmex_assembly_and_zero_false_accepts(self) -> None:
        pdf_path = Path("/storage/emulated/0/Download/The Matrix Calculus You Need For Deep Learning.pdf")
        if not pdf_path.exists():
            self.skipTest("The Matrix Calculus PDF not present locally")
        with fitz.open(str(pdf_path)) as doc:
            cmex_accepted_total = 0
            for pno in (8, 10):
                res = extract_math_from_page(doc[pno - 1], page_number=pno)
                cmex_accepted_total += sum(
                    1
                    for d in res.all_decisions
                    if d.candidate_type == "cmex_delimiter" and d.outcome == DecisionOutcome.ACCEPTED.value
                )
                for reg in res.regions:
                    if reg.outcome == DecisionOutcome.ACCEPTED.value and reg.typst_output:
                        for bad in ("\uf8ee", "\uf8ef", "\uf8f0", "\uf8f9", "\uf8fa", "\uf8fb", "\x12", "\x13", "\u20dd"):
                            self.assertNotIn(bad, reg.typst_output)
            self.assertGreater(cmex_accepted_total, 0, "Expected verified CMEX10 assemblies on doc_mc_2018 p.8/p.10")


if __name__ == "__main__":
    unittest.main()
