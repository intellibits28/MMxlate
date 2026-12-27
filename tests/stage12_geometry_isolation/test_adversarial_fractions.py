"""Phase 3 tests: synthetic adversarial fraction isolation fixtures."""

from __future__ import annotations

import unittest

from processors.math_extraction_poc import (
    DecisionOutcome,
    GlyphBox,
    NormalizedPageGeometry,
    PageGeometryMetadata,
    VectorLine,
    extract_math_from_normalized_page,
)
from processors.math_ir import BinaryOpNode, FractionNode, NumberNode, RelationNode, ScriptNode, SymbolNode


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


def _bar(lid: str, x0: float, y: float, x1: float) -> VectorLine:
    return VectorLine(line_id=lid, bbox=(x0, y, x1, y), stroke_width=0.5, page_number=1, orientation="horizontal")


def _norm(glyphs: list[GlyphBox], lines: list[VectorLine], *, body_fs: float = 10.0) -> NormalizedPageGeometry:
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
    return NormalizedPageGeometry(metadata=meta, glyphs=tuple(glyphs), vector_lines=tuple(lines))


class AdversarialFractionIsolationTests(unittest.TestCase):
    def test_01_fraction_directly_below_inline_equation_no_bleed(self) -> None:
        # Mirrors Failure A topology: `used N_alpha = 10 in` directly above `alpha + pi/(4 N_alpha) is`
        y_top = 100.0
        y_bot = 112.0
        glyphs = (
            _word("u", "used", 40.0, y_top)
            + [
                _g("n1", "N", 70.0, y_top, w=7.5, font_name="CMMI10"),
                _g("a1", "α", 78.0, y_top + 3.8, w=5.2, fs=7.0, font_name="CMMI7"),
                _g("eq1", "=", 86.0, y_top, w=7.0, font_name="CMR10"),
                _g("d1", "1", 96.0, y_top, w=5.0, font_name="CMR10"),
                _g("d0", "0", 101.0, y_top, w=5.0, font_name="CMR10"),
            ]
            + _word("in1", "our", 110.0, y_top)
            + _word("in2", "tests", 130.0, y_top)
            + _word("th", "the", 40.0, y_bot)
            + [
                _g("al2", "α", 60.0, y_bot, w=6.0, font_name="CMMI10"),
                _g("pl2", "+", 68.0, y_bot, w=7.0, font_name="CMR10"),
                # Numerator pi directly underneath '=' of N_alpha = 10
                _g("pi2", "π", 85.0, y_bot - 2.0, w=5.0, fs=7.0, font_name="CMMI7"),
                _g("f4", "4", 81.0, y_bot + 6.0, w=4.5, fs=7.0, font_name="CMR7"),
                _g("fN", "N", 86.0, y_bot + 6.0, w=6.0, fs=7.0, font_name="CMMI7"),
                _g("fa", "α", 92.5, y_bot + 8.5, w=4.5, fs=5.0, font_name="CMMI5"),
            ]
            + _word("is2", "is", 102.0, y_bot)
        )
        lines = [_bar("b1", 80.5, y_bot + 5.5, 97.5)]
        res = extract_math_from_normalized_page(_norm(glyphs, lines))
        accepted = [r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertTrue(any(r.typst_output == "N_alpha = 10" for r in accepted), f"Accepted: {[(r.typst_output, r.bbox) for r in accepted]}")
        self.assertFalse(any("pi 10" in (r.typst_output or "") for r in accepted))

    def test_02_fraction_directly_above_inline_equation_no_bleed(self) -> None:
        y_top = 100.0
        y_bot = 113.5
        glyphs = (
            _word("s1", "since", 40.0, y_top)
            + [
                _g("num", "π", 82.0, y_top - 2.0, w=5.0, fs=7.0, font_name="CMMI7"),
                _g("den", "2", 82.0, y_top + 6.0, w=5.0, fs=7.0, font_name="CMR7"),
            ]
            + _word("is1", "is", 95.0, y_top)
            + _word("w1", "where", 40.0, y_bot)
            + [
                _g("x2", "x", 74.0, y_bot, w=6.0, font_name="CMMI10"),
                _g("eq2", "=", 82.0, y_bot, w=7.0, font_name="CMR10"),
                _g("v2", "5", 91.0, y_bot, w=5.0, font_name="CMR10"),
            ]
            + _word("h2", "holds", 100.0, y_bot)
        )
        lines = [_bar("b1", 79.0, y_top + 5.2, 89.0)]
        res = extract_math_from_normalized_page(_norm(glyphs, lines))
        accepted = [r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertTrue(any(r.typst_output == "x = 5" for r in accepted), f"Accepted: {[r.typst_output for r in accepted]}")
        self.assertFalse(any("2" in (r.typst_output or "") and "5" in (r.typst_output or "") for r in accepted))

    def test_03_numerator_glyph_close_to_upper_display_eq_no_steal(self) -> None:
        # Display equation x = 3 at y=100 directly above standalone fraction 7/y at y=114
        glyphs = [
            _g("x", "x", 70.0, 100.0, font_name="CMMI10"),
            _g("eq", "=", 80.0, 100.0, font_name="CMR10"),
            _g("n3", "3", 90.0, 100.0, font_name="CMR10"),
            _g("n7", "7", 82.0, 111.0, fs=7.0, font_name="CMR7"),
            _g("dy", "y", 82.0, 121.0, fs=7.0, font_name="CMMI7"),
        ]
        lines = [_bar("b1", 79.0, 119.5, 91.0)]
        res = extract_math_from_normalized_page(_norm(glyphs, lines))
        accepted = [r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertTrue(any(r.typst_output == "x = 3" for r in accepted))
        self.assertTrue(any(r.typst_output == "frac(7, y)" for r in accepted), f"Accepted: {[r.typst_output for r in accepted]}")
        self.assertFalse(any("7" in (r.typst_output or "") and "3" in (r.typst_output or "") for r in accepted))

    def test_04_denominator_glyph_close_to_lower_equation_no_steal(self) -> None:
        glyphs = [
            _g("na", "a", 82.0, 100.0, fs=7.0, font_name="CMMI7"),
            _g("db", "b", 82.0, 110.0, fs=7.0, font_name="CMMI7"),
            _g("y", "y", 72.0, 121.5, font_name="CMMI10"),
            _g("eq", "=", 82.0, 121.5, font_name="CMR10"),
            _g("z", "z", 92.0, 121.5, font_name="CMMI10"),
        ]
        lines = [_bar("b1", 79.0, 108.5, 91.0)]
        res = extract_math_from_normalized_page(_norm(glyphs, lines))
        accepted = [r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertTrue(any(r.typst_output == "frac(a, b)" for r in accepted))
        self.assertTrue(any(r.typst_output == "y = z" for r in accepted))

    def test_05_different_font_sizes_in_adjacent_lines_isolated(self) -> None:
        # 6pt footnote fraction immediately below 11pt inline equation
        y_top = 100.0
        y_bot = 113.0
        glyphs = (
            _word("w0", "gives", 40.0, y_top, fs=11.0)
            + [
                _g("k", "k", 75.0, y_top, fs=11.0, font_name="CMMI10"),
                _g("eq", "=", 85.0, y_top, fs=11.0, font_name="CMR10"),
                _g("n1", "4", 95.0, y_top, fs=11.0, font_name="CMR10"),
            ]
            + _word("w1", "times", 106.0, y_top, fs=11.0)
            + _word("fn", "note", 40.0, y_bot, fs=6.5)
            + [
                _g("fn_p", "p", 86.0, y_bot - 1.5, w=4.0, fs=5.0, font_name="CMMI5"),
                _g("fn_q", "q", 86.0, y_bot + 4.5, w=4.0, fs=5.0, font_name="CMMI5"),
            ]
            + _word("fn2", "ratio", 96.0, y_bot, fs=6.5)
        )
        lines = [_bar("b_fn", 84.5, y_bot + 3.8, 91.5)]
        res = extract_math_from_normalized_page(_norm(glyphs, lines, body_fs=11.0))
        accepted = [r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertTrue(any(r.typst_output == "k = 4" for r in accepted))
        self.assertFalse(any("p" in (r.typst_output or "") and "4" in (r.typst_output or "") for r in accepted))

    def test_06_dense_horizontal_alignment_multiple_fractions(self) -> None:
        # Dense two stacked display fractions at identical x coordinates separated vertically
        glyphs = [
            _g("a", "a", 100.0, 100.0, font_name="CMMI10"),
            _g("b", "b", 100.0, 113.0, font_name="CMMI10"),
            _g("c", "c", 100.0, 134.0, font_name="CMMI10"),
            _g("d", "d", 100.0, 147.0, font_name="CMMI10"),
        ]
        lines = [_bar("b_top", 98.0, 111.5, 108.0), _bar("b_bot", 98.0, 145.5, 108.0)]
        res = extract_math_from_normalized_page(_norm(glyphs, lines))
        accepted = [r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        typsts = sorted(r.typst_output or "" for r in accepted)
        self.assertEqual(typsts, ["frac(a, b)", "frac(c, d)"])

    def test_07_stacked_fractions_within_one_bar_distance_never_steal_across_bars(self) -> None:
        # Directly verifies structures._select_bar_partitions intervening bar guard
        from processors.math_extraction_poc.structures import detect_fraction_candidates

        glyphs = [
            _g("a", "a", 100.0, 100.0, font_name="CMMI10"),
            _g("b", "b", 100.0, 111.5, font_name="CMMI10"),
            _g("c", "c", 100.0, 124.0, font_name="CMMI10"),
            _g("d", "d", 100.0, 135.5, font_name="CMMI10"),
        ]
        lines = [_bar("b1", 98.0, 110.5, 108.0), _bar("b2", 98.0, 134.5, 108.0)]
        cands, decs = detect_fraction_candidates(glyphs, lines, 10.0, 612.0)
        self.assertEqual(len(cands), 2)
        nums = sorted("".join(g.text for g in c.numerator_glyphs) for c in cands)
        dens = sorted("".join(g.text for g in c.denominator_glyphs) for c in cands)
        self.assertEqual(nums, ["a", "c"])
        self.assertEqual(dens, ["b", "d"])

    def test_08_legitimate_display_and_inline_fractions_reconstruct(self) -> None:
        # Display: y = (x + 1) / (x - 1)
        glyphs_disp = [
            _g("y", "y", 70.0, 107.0, font_name="CMMI10"),
            _g("eq", "=", 80.0, 107.0, font_name="CMR10"),
            _g("nx", "x", 94.0, 100.0, font_name="CMMI10"),
            _g("np", "+", 102.0, 100.0, font_name="CMR10"),
            _g("n1", "1", 110.0, 100.0, font_name="CMR10"),
            _g("dx", "x", 94.0, 116.0, font_name="CMMI10"),
            _g("dm", "-", 102.0, 116.0, font_name="CMR10"),
            _g("d1", "1", 110.0, 116.0, font_name="CMR10"),
        ]
        lines_disp = [_bar("bf", 92.0, 112.0, 118.0)]
        res_disp = extract_math_from_normalized_page(_norm(glyphs_disp, lines_disp))
        acc_disp = [r for r in res_disp.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertEqual(len(acc_disp), 1)
        self.assertEqual(acc_disp[0].typst_output, "y = frac(x + 1, x - 1)")
        self.assertIsInstance(acc_disp[0].expression.root, RelationNode)
        self.assertIsInstance(acc_disp[0].expression.root.right, FractionNode)


if __name__ == "__main__":
    unittest.main()
