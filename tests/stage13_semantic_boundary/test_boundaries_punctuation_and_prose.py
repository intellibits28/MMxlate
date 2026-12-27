"""Stage 13 regression & adversarial tests: punctuation, adjacent equations, prose, and typography (Categories C-F)."""

from __future__ import annotations

import unittest

from processors.math_extraction_poc import (
    DecisionOutcome,
    GlyphBox,
    NormalizedPageGeometry,
    PageGeometryMetadata,
    extract_math_from_normalized_page,
)


def _meta() -> PageGeometryMetadata:
    return PageGeometryMetadata(
        page_number=1,
        rotation=0,
        mediabox=(0.0, 0.0, 612.0, 792.0),
        cropbox=(0.0, 0.0, 612.0, 792.0),
        page_rect=(0.0, 0.0, 612.0, 792.0),
        cropbox_offset=(0.0, 0.0),
        normalized_angle=0,
        body_font_size=10.0,
    )


def _g(
    gid: str,
    text: str,
    x0: float,
    y0: float,
    *,
    w: float = 5.5,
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


def _word(prefix: str, word: str, x0: float, y0: float, *, font_name: str = "CMR10", step: float = 5.0) -> list[GlyphBox]:
    return [_g(f"{prefix}_{i}", ch, x0 + i * step, y0, w=step - 0.5, font_name=font_name) for i, ch in enumerate(word)]


class Stage13BoundariesPunctuationAndProseTests(unittest.TestCase):
    def test_01_catC_trailing_punctuation_trimmed_safely_decimals_and_intervals_preserved(self) -> None:
        y = 100.0
        cases = [
            # x = 5,
            (
                _word("w1", "where", 40.0, y)
                + [
                    _g("x", "x", 72.0, y, font_name="CMMI10"),
                    _g("eq", "=", 80.5, y, w=7.0, font_name="CMR10"),
                    _g("d5", "5", 90.5, y, w=5.0, font_name="CMR10"),
                    _g("cm", ",", 95.5, y, w=2.5, font_name="CMR10"),
                ]
                + _word("w2", "which", 102.0, y),
                "x = 5",
            ),
            # f(x) = 0.
            (
                _word("f1", "so", 40.0, y)
                + [
                    _g("f", "f", 56.0, y, w=5.0, font_name="CMMI10"),
                    _g("lp", "(", 61.2, y, w=3.2, font_name="CMR10"),
                    _g("x", "x", 64.5, y, w=5.5, font_name="CMMI10"),
                    _g("rp", ")", 70.1, y, w=3.2, font_name="CMR10"),
                    _g("eq", "=", 76.0, y, w=7.0, font_name="CMR10"),
                    _g("z", "0", 86.0, y, w=5.0, font_name="CMR10"),
                    _g("dot", ".", 91.0, y, w=2.5, font_name="CMMI10"),
                ]
                + _word("f2", "Next", 98.0, y),
                "f(x) = 0",
            ),
            # x > 2;
            (
                [
                    _g("x", "x", 50.0, y, font_name="CMMI10"),
                    _g("gt", ">", 58.5, y, w=7.0, font_name="CMMI10"),
                    _g("d2", "2", 68.5, y, w=5.0, font_name="CMR10"),
                    _g("sc", ";", 73.6, y, w=2.5, font_name="CMR10"),
                ],
                "x > 2",
            ),
            # a = 1:
            (
                [
                    _g("a", "a", 50.0, y, font_name="CMMI10"),
                    _g("eq", "=", 58.5, y, w=7.0, font_name="CMR10"),
                    _g("d1", "1", 68.5, y, w=5.0, font_name="CMR10"),
                    _g("cl", ":", 73.6, y, w=2.5, font_name="CMMI10"),
                ],
                "a = 1",
            ),
            # Decimal + interval preserved: [-pi, pi].
            (
                _word("i1", "on", 40.0, y)
                + [
                    _g("lb", "[", 56.0, y, w=3.0, font_name="CMR10"),
                    _g("mn", "−", 59.0, y, w=6.5, font_name="CMSY10"),
                    _g("p1", "π", 65.5, y, w=5.5, font_name="CMMI10"),
                    _g("cm", ",", 71.0, y, w=2.5, font_name="CMR10"),
                    _g("p2", "π", 75.5, y, w=5.5, font_name="CMMI10"),
                    _g("rb", "]", 81.2, y, w=3.0, font_name="CMR10"),
                    _g("dt", ".", 84.3, y, w=2.5, font_name="CMR10"),
                ]
                + _word("i2", "Then", 92.0, y),
                "[-pi, pi]",
            ),
        ]
        for glyphs, expected in cases:
            res = extract_math_from_normalized_page(NormalizedPageGeometry(metadata=_meta(), glyphs=tuple(glyphs), vector_lines=()))
            acc = [r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
            self.assertEqual(len(acc), 1, expected)
            self.assertEqual(acc[0].typst_output, expected)

    def test_02_catD_adjacent_same_line_equations_split_when_separated_and_fail_closed_when_jammed(self) -> None:
        y = 120.0
        # Wide gap (~24pt) between x = 2 and y = 3 -> cleanly split into two accepted equations
        gs_wide = [
            _g("x", "x", 50.0, y, font_name="CMMI10"),
            _g("e1", "=", 58.5, y, w=7.0, font_name="CMR10"),
            _g("n2", "2", 68.5, y, w=5.0, font_name="CMR10"),
            _g("yy", "y", 98.0, y, font_name="CMMI10"),
            _g("e2", "=", 106.5, y, w=7.0, font_name="CMR10"),
            _g("n3", "3", 116.5, y, w=5.0, font_name="CMR10"),
        ]
        r_wide = extract_math_from_normalized_page(NormalizedPageGeometry(metadata=_meta(), glyphs=tuple(gs_wide), vector_lines=()))
        acc_wide = [r.typst_output for r in r_wide.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertEqual(acc_wide, ["x = 2", "y = 3"])

        # Same-line inline wide gap with f(x) = 0    g(x) = 1
        gs_funcs = (
            _word("p0a", "where", 5.0, y)
            + _word("p0b", "both", 34.0, y)
            + [
                _g("f", "f", 58.0, y, w=5.0, font_name="CMMI10"),
                _g("l1", "(", 63.2, y, w=3.2, font_name="CMR10"),
                _g("x1", "x", 66.5, y, w=5.0, font_name="CMMI10"),
                _g("r1", ")", 71.6, y, w=3.2, font_name="CMR10"),
                _g("e1", "=", 77.5, y, w=7.0, font_name="CMR10"),
                _g("d0", "0", 87.5, y, w=5.0, font_name="CMR10"),
                _g("g", "g", 106.0, y, w=5.0, font_name="CMMI10"),
                _g("l2", "(", 111.2, y, w=3.2, font_name="CMR10"),
                _g("x2", "x", 114.5, y, w=5.0, font_name="CMMI10"),
                _g("r2", ")", 119.6, y, w=3.2, font_name="CMR10"),
                _g("e2", "=", 125.5, y, w=7.0, font_name="CMR10"),
                _g("d1", "1", 135.5, y, w=5.0, font_name="CMR10"),
            ]
            + _word("p1", "hold", 145.0, y)
        )
        # Note inline max_adj_gap is 9.5pt, so 104.0 - 90.5 = 13.5pt > 9.5pt splits at band-run boundary naturally!
        r_funcs = extract_math_from_normalized_page(NormalizedPageGeometry(metadata=_meta(), glyphs=tuple(gs_funcs), vector_lines=()))
        acc_funcs = [r.typst_output for r in r_funcs.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertEqual(acc_funcs, ["f(x) = 0", "g(x) = 1"])

        # Jammed adjacent equations (`x = 2  y = 3`, gap 6.5pt) -> MUST fail closed (adjacent_expression_contamination)
        gs_jam = [
            _g("x", "x", 50.0, y, font_name="CMMI10"),
            _g("e1", "=", 58.5, y, w=7.0, font_name="CMR10"),
            _g("n2", "2", 68.5, y, w=5.0, font_name="CMR10"),
            _g("yy", "y", 80.0, y, font_name="CMMI10"),
            _g("e2", "=", 88.5, y, w=7.0, font_name="CMR10"),
            _g("n3", "3", 98.5, y, w=5.0, font_name="CMR10"),
        ]
        r_jam = extract_math_from_normalized_page(NormalizedPageGeometry(metadata=_meta(), glyphs=tuple(gs_jam), vector_lines=()))
        self.assertEqual([r for r in r_jam.regions if r.outcome == DecisionOutcome.ACCEPTED.value], [])
        self.assertTrue(any(r.uncertainty_reason == "adjacent_expression_contamination" for r in r_jam.regions))

    def test_03_catE_inline_prose_and_parenthetical_prose_never_accepted(self) -> None:
        y = 100.0
        # 1. "The distance is 15 m, and the mass is 5 kg." (prose with physical units, no math expression)
        prose1 = (
            _word("w1", "The", 30.0, y)
            + _word("w2", "distance", 50.0, y)
            + _word("w3", "is", 95.0, y)
            + [_g("d1", "1", 109.0, y, w=5.0), _g("d5", "5", 114.0, y, w=5.0), _g("um", "m,", 123.0, y, w=10.0)]
            + _word("w4", "and", 137.0, y)
            + _word("w5", "the", 158.0, y)
            + _word("w6", "mass", 178.0, y)
            + _word("w7", "is", 204.0, y)
            + [_g("d5b", "5", 218.0, y, w=5.0)]
            + _word("ukg", "kg.", 227.0, y)
        )
        r1 = extract_math_from_normalized_page(NormalizedPageGeometry(metadata=_meta(), glyphs=tuple(prose1), vector_lines=()))
        self.assertEqual([r for r in r1.regions if r.outcome == DecisionOutcome.ACCEPTED.value], [])

        # 2. Pure-prose sentences without math fonts/ops yield 0 accepted regions; embedded CMMI symbols extract ONLY symbol (zero prose contamination)
        for words, expected_accepted in [
            ([("Let", 30.0, "CMR10"), ("m", 50.0, "CMR10"), ("be", 62.0, "CMR10"), ("the", 78.0, "CMR10"), ("mass", 98.0, "CMR10"), ("of", 125.0, "CMR10"), ("object.", 140.0, "CMR10")], []),
            ([("The", 30.0, "CMR10"), ("value", 52.0, "CMR10"), ("of", 82.0, "CMR10"), ("x", 96.0, "CMR10"), ("is", 106.0, "CMR10"), ("approximately", 120.0, "CMR10"), ("10.", 190.0, "CMR10")], []),
            ([("Let", 30.0, "CMR10"), ("m", 50.0, "CMMI10"), ("be", 62.0, "CMR10"), ("the", 78.0, "CMR10"), ("mass", 98.0, "CMR10"), ("of", 125.0, "CMR10"), ("object.", 140.0, "CMR10")], ["m"]),
        ]:
            gs = []
            for idx, (w, x0, fn) in enumerate(words):
                gs.extend(_word(f"t{idx}", w, x0, y, font_name=fn))
            rr = extract_math_from_normalized_page(NormalizedPageGeometry(metadata=_meta(), glyphs=tuple(gs), vector_lines=()))
            self.assertEqual([r.typst_output for r in rr.regions if r.outcome == DecisionOutcome.ACCEPTED.value], expected_accepted, words)

        # 3. Parenthetical prose citation `Google (2020).` and `(grams):` MUST be rejected
        cit = (
            _word("c", "Google", 50.0, y, font_name="TimesNewRoman", step=4.8)
            + [
                _g("lp", "(", 82.0, y, w=3.2, font_name="TimesNewRoman"),
                _g("n2", "2", 85.2, y, w=4.8, font_name="TimesNewRoman"),
                _g("n0a", "0", 90.0, y, w=4.8, font_name="TimesNewRoman"),
                _g("n2b", "2", 94.8, y, w=4.8, font_name="TimesNewRoman"),
                _g("n0b", "0", 99.6, y, w=4.8, font_name="TimesNewRoman"),
                _g("rp", ")", 104.4, y, w=3.2, font_name="TimesNewRoman"),
                _g("dt", ".", 107.6, y, w=2.5, font_name="TimesNewRoman"),
            ]
        )
        r_cit = extract_math_from_normalized_page(NormalizedPageGeometry(metadata=_meta(), glyphs=tuple(cit), vector_lines=()))
        self.assertEqual([r for r in r_cit.regions if r.outcome == DecisionOutcome.ACCEPTED.value], [])

        grams = (
            [_g("lp", "(", 50.0, y, w=3.2, font_name="MinionPro-Regular")]
            + _word("gr", "grams", 53.2, y, font_name="MinionPro-Regular", step=4.6)
            + [
                _g("rp", ")", 76.2, y, w=3.2, font_name="MinionPro-Regular"),
                _g("cl", ":", 79.4, y, w=2.5, font_name="MinionPro-Regular"),
            ]
        )
        r_gr = extract_math_from_normalized_page(NormalizedPageGeometry(metadata=_meta(), glyphs=tuple(grams), vector_lines=()))
        self.assertEqual([r for r in r_gr.regions if r.outcome == DecisionOutcome.ACCEPTED.value], [])

    def test_04_catF_typography_upright_ops_mixed_fonts_scripts_and_wide_gap_italic(self) -> None:
        # 1. Upright known math function `sin(x) = 0` must reconstruct cleanly
        y = 100.0
        gs_sin = (
            _word("fn", "sin", 50.0, y, font_name="CMR10", step=4.8)
            + [
                _g("lp", "(", 64.5, y, w=3.2, font_name="CMR10"),
                _g("x", "x", 67.8, y, w=5.5, font_name="CMMI10"),
                _g("rp", ")", 73.4, y, w=3.2, font_name="CMR10"),
                _g("eq", "=", 79.5, y, w=7.0, font_name="CMR10"),
                _g("z", "0", 89.5, y, w=5.0, font_name="CMR10"),
            ]
        )
        r_sin = extract_math_from_normalized_page(NormalizedPageGeometry(metadata=_meta(), glyphs=tuple(gs_sin), vector_lines=()))
        acc_sin = [r for r in r_sin.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertEqual(len(acc_sin), 1)
        self.assertEqual(acc_sin[0].typst_output, 'op("sin")(x) = 0')

        # 2. Italic unit-like symbol `m` separated by wide gap (`gap = 4.0pt` after `10`) -> unresolved_symbol_role (fail closed!)
        gs_wide_it = (
            _word("p1", "where", 30.0, y)
            + [
                _g("x", "x", 62.0, y, font_name="CMMI10"),
                _g("eq", "=", 70.5, y, w=7.0, font_name="CMR10"),
                _g("d1", "1", 80.5, y, w=5.0, font_name="CMR10"),
                _g("d0", "0", 85.5, y, w=5.0, font_name="CMR10"),
                _g("um", "m", 94.5, y, w=8.0, font_name="CMMI10"),
            ]
            + _word("p2", "holds", 106.5, y)
        )
        r_wide_it = extract_math_from_normalized_page(NormalizedPageGeometry(metadata=_meta(), glyphs=tuple(gs_wide_it), vector_lines=()))
        self.assertEqual([r for r in r_wide_it.regions if r.outcome == DecisionOutcome.ACCEPTED.value], [])
        self.assertTrue(any(r.uncertainty_reason == "unresolved_symbol_role" for r in r_wide_it.regions))

        # 3.Adjacent-line prose below inline `|z| < 15 m, surpassing` does not bleed across vertical lines
        y2 = 112.0
        gs_multi = (
            _word("p1", "within", 40.0, y)
            + [
                _g("b1", "|", 73.5, y, w=2.8, font_name="CMSY10"),
                _g("z", "z", 76.5, y, w=4.6, font_name="CMMI10"),
                _g("b2", "|", 81.5, y, w=2.8, font_name="CMSY10"),
                _g("lt", "<", 88.0, y, w=7.5, font_name="CMMI10"),
                _g("d1", "1", 99.2, y, w=5.0, font_name="CMR10"),
                _g("d5", "5", 104.2, y, w=5.0, font_name="CMR10"),
                _g("um", "m", 113.1, y, w=8.0, font_name="CMR10"),
                _g("com", ",", 121.1, y, w=2.8, font_name="CMR10"),
            ]
            + _word("p2", "surpassing", 128.0, y)
            + _word("bot1", "initial", 40.0, y2)
            + _word("bot2", "expectations", 78.0, y2)
        )
        r_multi = extract_math_from_normalized_page(NormalizedPageGeometry(metadata=_meta(), glyphs=tuple(gs_multi), vector_lines=()))
        acc_m = [r for r in r_multi.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertEqual(len(acc_m), 1)
        self.assertEqual(acc_m[0].typst_output, "abs(z) < 15")


if __name__ == "__main__":
    unittest.main()
