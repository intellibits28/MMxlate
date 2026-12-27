"""Phase 3 tests: annotation/script adversarial cases, negative controls, and positive controls."""

from __future__ import annotations

import unittest

from processors.math_extraction_poc import (
    DecisionOutcome,
    GlyphBox,
    MathRegionCandidate,
    NormalizedPageGeometry,
    PageGeometryMetadata,
    build_expression_for_region,
    extract_math_from_normalized_page,
)
from processors.math_ir import (
    AlignedEquationsNode,
    BinaryOpNode,
    DelimitedNode,
    FractionNode,
    NumberNode,
    RelationNode,
    ScriptNode,
    SymbolNode,
    SymbolStyle,
    MathExpression,
)
from processors.math_extraction_poc.gate import evaluate_expression_post_gate


def _g(
    gid: str,
    text: str,
    x0: float,
    y0: float,
    *,
    w: float = 6.0,
    fs: float = 10.0,
    font_name: str = "CMR10",
    baseline_y: float | None = None,
) -> GlyphBox:
    base = baseline_y if baseline_y is not None else (y0 + fs * 0.80)
    return GlyphBox(
        glyph_id=gid,
        text=text,
        bbox=(x0, y0, x0 + w, y0 + fs),
        baseline_y=base,
        font_size=fs,
        font_name=font_name,
        page_number=1,
        source_text=text,
    )


def _word(prefix: str, word: str, x0: float, y0: float, *, fs: float = 10.0, font_name: str = "NimbusRomNo9L-Regu", step: float = 5.2) -> list[GlyphBox]:
    return [
        _g(f"{prefix}_{i}", ch, x0 + i * step, y0, w=step - 0.5, fs=fs, font_name=font_name)
        for i, ch in enumerate(word)
    ]


def _norm(glyphs: list[GlyphBox], *, body_fs: float = 10.0) -> NormalizedPageGeometry:
    meta = PageGeometryMetadata(
        page_number=1,
        rotation=0,
        mediabox=(0.0, 0.0, 612.0, 792.0),
        cropbox=(0.0, 0.0, 612.0, 792.0),
        page_rect=(0.0, 0.0, 612.0, 792.0),
        cropbox_offset=(0.0, 0.0),
        normalized_angle=0,
        body_font_size=body_fs,
    )
    return NormalizedPageGeometry(metadata=meta, glyphs=tuple(glyphs), vector_lines=())


class AdversarialAnnotationsAndScriptsTests(unittest.TestCase):
    def test_01_circled_numeral_below_inline_equation_no_bleed(self) -> None:
        # Mirrors Failure B: `gamma = 2.2 is` directly above `labeled 1 represents` (7.97pt '1')
        y_top = 100.0
        y_bot = 112.0
        glyphs = (
            _word("p0", "with", 40.0, y_top)
            + [
                _g("gam", "γ", 65.0, y_top, w=5.2, font_name="CMMI10", baseline_y=107.8),
                _g("eq", "=", 74.0, y_top, w=7.5, font_name="CMR10", baseline_y=107.8),
                _g("d2a", "2", 85.0, y_top, w=5.0, font_name="CMR10", baseline_y=107.8),
                _g("dot", ".", 90.0, y_top, w=2.8, font_name="CMMI10", baseline_y=107.8),
                _g("d2b", "2", 92.8, y_top, w=5.0, font_name="CMR10", baseline_y=107.8),
            ]
            + _word("p1", "is", 102.0, y_top)
            + _word("b1", "labeled", 40.0, y_bot)
            + [_g("circ1", "1", 87.0, y_bot + 1.5, w=4.0, fs=7.97, font_name="NimbusRomNo9L-Regu", baseline_y=119.5)]
            + _word("b2", "represents", 98.0, y_bot)
        )
        from processors.math_extraction_poc.geometry import normalize_page_geometry
        norm_2col = normalize_page_geometry(glyphs, (), page_number=1, page_rect=(0.0, 0.0, 612.0, 792.0))
        res = extract_math_from_normalized_page(norm_2col)
        accepted = [r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0].typst_output, "gamma = 2.2")
        self.assertIsInstance(accepted[0].expression.root, RelationNode)
        self.assertIsInstance(accepted[0].expression.root.right, NumberNode)
        self.assertEqual(accepted[0].expression.root.right.value, "2.2")

    def test_02_circled_numeral_above_inline_equation_no_bleed(self) -> None:
        y_top = 100.0
        y_bot = 112.0
        glyphs = (
            _word("a1", "step", 40.0, y_top)
            + [_g("c2", "2", 78.0, y_top + 1.5, w=4.0, fs=7.9, font_name="NimbusRomNo9L-Regu", baseline_y=107.8)]
            + _word("a2", "yields", 88.0, y_top)
            + _word("b0", "where", 40.0, y_bot)
            + [
                _g("x", "x", 72.0, y_bot, font_name="CMMI10", baseline_y=119.8),
                _g("eq", "=", 80.0, y_bot, font_name="CMR10", baseline_y=119.8),
                _g("n3", "3", 90.0, y_bot, w=5.0, font_name="CMR10", baseline_y=119.8),
                _g("nd", ".", 95.0, y_bot, w=2.8, font_name="CMMI10", baseline_y=119.8),
                _g("n5", "5", 97.8, y_bot, w=5.0, font_name="CMR10", baseline_y=119.8),
            ]
            + _word("b1", "holds", 108.0, y_bot)
        )
        from processors.math_extraction_poc.geometry import normalize_page_geometry
        norm_2col = normalize_page_geometry(glyphs, (), page_number=1, page_rect=(0.0, 0.0, 612.0, 792.0))
        res = extract_math_from_normalized_page(norm_2col)
        accepted = [r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0].typst_output, "x = 3.5")

    def test_03_equation_number_above_and_beside_expression_isolated(self) -> None:
        glyphs = [
            _g("x", "x", 100.0, 100.0, font_name="CMMI10"),
            _g("eq", "=", 110.0, 100.0, font_name="CMR10"),
            _g("n", "7", 120.0, 100.0, font_name="CMR10"),
            # Equation number (1) separated by horizontal tag gap on right of same equation
            _g("op", "(", 136.0, 100.0, font_name="CMR10"),
            _g("t1", "1", 142.0, 100.0, font_name="CMR10"),
            _g("cl", ")", 148.0, 100.0, font_name="CMR10"),
        ]
        from processors.math_extraction_poc.geometry import normalize_page_geometry
        norm_2col = normalize_page_geometry(glyphs, (), page_number=1, page_rect=(0.0, 0.0, 612.0, 792.0))
        res = extract_math_from_normalized_page(norm_2col)
        accepted = [r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertEqual([r.typst_output for r in accepted], ["x = 7 quad (1)"])
        self.assertEqual(accepted[0].expression.equation_tag, "1")

    def test_04_direct_region_cross_line_contamination_blocked_with_source_preserved(self) -> None:
        # Defense-in-depth: even if another line's glyph ('1' at y=113.5) is placed in candidate,
        # builder must fail closed as AMBIGUOUS (cross_line_vertical_contamination), never gamma = 2 1^(. 2).
        g_list = (
            _g("g0", "γ", 10.0, 100.0, w=5.2, font_name="CMMI10", baseline_y=107.6),
            _g("g1", "=", 20.0, 100.0, w=7.5, font_name="CMR10", baseline_y=107.6),
            _g("g2", "2", 31.0, 100.0, w=5.0, font_name="CMR10", baseline_y=107.6),
            _g("g3", "1", 33.5, 113.5, w=4.0, fs=7.97, font_name="NimbusRomNo9L-Regu", baseline_y=119.5),
            _g("g4", ".", 36.2, 100.0, w=2.8, font_name="CMMI10", baseline_y=107.6),
            _g("g5", "2", 39.0, 100.0, w=5.0, font_name="CMR10", baseline_y=107.6),
        )
        bb = (10.0, 100.0, 44.0, 121.5)
        reg = MathRegionCandidate(
            region_id="cross_line_inject",
            page_number=1,
            column_index=0,
            bbox=bb,
            glyphs=g_list,
            vector_lines=(),
            source_text="γ=21.2",
            is_inline=True,
        )
        out = build_expression_for_region(reg, 10.0, 612.0)
        self.assertEqual(out.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(out.uncertainty_reason, "cross_line_vertical_contamination")
        self.assertEqual(out.source_text, "γ=21.2")
        self.assertEqual(out.bbox, bb)

    def test_05_punctuation_script_fabrication_rejected_post_gate(self) -> None:
        reg = MathRegionCandidate(
            region_id="punct_script",
            page_number=1,
            column_index=0,
            bbox=(10.0, 100.0, 30.0, 110.0),
            glyphs=(_g("g1", "1", 10.0, 100.0),),
            vector_lines=(),
            source_text="1^.",
            is_inline=True,
        )
        fake_ast = MathExpression(
            root=ScriptNode(
                base=NumberNode(value="1"),
                superscript=SymbolNode(name=".", style=SymbolStyle.ITALIC.value),
            ),
            display_mode="inline",
        )
        chk = evaluate_expression_post_gate(reg, fake_ast, '1^(italic("."))')
        self.assertFalse(chk.passed)
        self.assertEqual(chk.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(chk.reason, "punctuation_script_fabrication")

    def test_06_punctuation_near_superscript_never_becomes_script(self) -> None:
        # e.g. inline `x^2.` at end of sentence: trailing period must be trimmed, leaving x^2
        glyphs = (
            _word("w0", "gives", 40.0, 100.0)
            + [
                _g("x", "x", 72.0, 100.0, font_name="CMMI10", baseline_y=108.0),
                _g("p2", "2", 78.5, 97.5, w=4.5, fs=7.0, font_name="CMR7", baseline_y=103.5),
                _g("dot", ".", 83.2, 100.0, w=2.5, font_name="NimbusRomNo9L-Regu", baseline_y=108.0),
            ]
            + _word("w1", "next", 92.0, 100.0)
        )
        from processors.math_extraction_poc.geometry import normalize_page_geometry
        norm_2col = normalize_page_geometry(glyphs, (), page_number=1, page_rect=(0.0, 0.0, 612.0, 792.0))
        res = extract_math_from_normalized_page(norm_2col)
        accepted = [r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0].typst_output, "x^2")

    def test_07_negative_controls_pure_prose_labels_and_isolated_symbols(self) -> None:
        prose = (
            _word("w1", "Ordinary", 40.0, 100.0)
            + _word("w2", "prose", 90.0, 100.0)
            + _word("w3", "sentences", 125.0, 100.0)
            + _word("w4", "contain", 180.0, 100.0)
            + _word("w5", "numbers", 225.0, 100.0)
            + [_g("yr", "2026", 270.0, 100.0, w=20.0, font_name="NimbusRomNo9L-Regu")]
            + _word("lbl", "Sigmoid", 40.0, 125.0)
            + _word("lbl2", "Function", 85.0, 125.0)
        )
        res = extract_math_from_normalized_page(_norm(prose))
        self.assertEqual([r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value], [])

    def test_08_positive_controls_scripts_mixed_font_delimiters_aligned_two_column(self) -> None:
        # Legitimate inline subscript+superscript x_i^2, paired |v|, and two-column separation
        glyphs = (
            # Col 0 inline mixed-font x_i^2 and |v|
            _word("c0a", "where", 40.0, 100.0)
            + [
                _g("x0", "x", 74.0, 100.0, font_name="CMMI10", baseline_y=108.0),
                _g("si", "i", 80.5, 103.5, w=3.5, fs=7.0, font_name="CMMI7", baseline_y=109.6),
                _g("sp2", "2", 80.8, 97.5, w=4.5, fs=7.0, font_name="CMR7", baseline_y=103.5),
                _g("eq0", "=", 88.0, 100.0, font_name="CMR10", baseline_y=108.0),
                _g("b0", "|", 97.0, 100.0, w=3.0, font_name="CMSY10", baseline_y=108.0),
                _g("v0", "v", 101.0, 100.0, font_name="CMMI10", baseline_y=108.0),
                _g("b1", "|", 107.5, 100.0, w=3.0, font_name="CMSY10", baseline_y=108.0),
            ]
            + _word("c0b", "holds", 116.0, 100.0)
            # Populate two prose rows cleanly in both columns so gutter detector identifies 2 columns
            + _word("pad0", "column", 40.0, 140.0)
            + _word("pad1", "one", 80.0, 140.0)
            + _word("pad2", "prose", 110.0, 140.0)
            + _word("pad3", "line", 145.0, 140.0)
            + _word("pad0b", "extra", 40.0, 160.0)
            + _word("pad1b", "words", 75.0, 160.0)
            + _word("pad4", "column", 350.0, 140.0)
            + _word("pad5", "two", 390.0, 140.0)
            + _word("pad6", "prose", 420.0, 140.0)
            + _word("pad7", "line", 455.0, 140.0)
            + _word("pad4b", "second", 350.0, 160.0)
            + _word("pad5b", "row", 395.0, 160.0)
            # Col 1 aligned equations
            + [
                _g("ay1", "y", 360.0, 100.0, font_name="CMMI10"),
                _g("ae1", "=", 372.0, 100.0, font_name="CMR10"),
                _g("a1", "1", 384.0, 100.0, font_name="CMR10"),
                _g("az2", "z", 360.0, 114.0, font_name="CMMI10"),
                _g("ae2", "<=", 372.0, 114.0, w=8.0, font_name="CMSY10"),
                _g("a2", "2", 384.0, 114.0, font_name="CMR10"),
            ]
        )
        # Note: use single-char relation '≤' for clean aligned equation check
        glyphs = [g if g.glyph_id != "ae2" else _g("ae2", "≤", 372.0, 114.0, font_name="CMSY10") for g in glyphs]
        from processors.math_extraction_poc.geometry import normalize_page_geometry
        norm_2col = normalize_page_geometry(glyphs, (), page_number=1, page_rect=(0.0, 0.0, 612.0, 792.0))
        res = extract_math_from_normalized_page(norm_2col)
        self.assertEqual(res.metadata.column_count, 2)
        accepted = [r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        col0_acc = [r for r in accepted if r.column_index == 0]
        col1_acc = [r for r in accepted if r.column_index == 1]
        self.assertEqual(len(col0_acc), 1)
        self.assertEqual(col0_acc[0].typst_output, "x_i^2 = abs(v)")
        self.assertEqual(len(col1_acc), 1)
        self.assertIsInstance(col1_acc[0].expression.root, AlignedEquationsNode)


if __name__ == "__main__":
    unittest.main()
