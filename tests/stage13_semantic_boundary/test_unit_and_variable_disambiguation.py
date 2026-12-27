"""Stage 13 regression & adversarial tests: expressions with physical units vs variables (Categories A & B + Stage 12 regressions)."""

from __future__ import annotations

import unittest
from pathlib import Path

import pymupdf as fitz

from processors.math_extraction_poc import (
    DecisionOutcome,
    GlyphBox,
    NormalizedPageGeometry,
    PageGeometryMetadata,
    VectorLine,
    extract_math_from_normalized_page,
    extract_math_from_page,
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


class Stage13UnitAndVariableDisambiguationTests(unittest.TestCase):
    def test_01_catA_inline_external_prose_unit_excluded_with_audit_decision(self) -> None:
        # "within |z| < 15 m, surpassing" with full word space ~3.9pt & upright CMR10 'm' matching prose font
        y = 100.0
        gs = (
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
        )
        res = extract_math_from_normalized_page(NormalizedPageGeometry(metadata=_meta(), glyphs=tuple(gs), vector_lines=()))
        acc = [r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertEqual(len(acc), 1)
        self.assertEqual(acc[0].typst_output, "abs(z) < 15")
        self.assertLess(acc[0].bbox[2], 113.0)
        sem_decs = [d for d in acc[0].decisions if d.candidate_type == "semantic_boundary"]
        self.assertTrue(any(d.validation_status == "excluded_external_prose_unit" for d in sem_decs))

    def test_02_catA_standalone_and_thin_space_unit_expressions_fail_closed(self) -> None:
        # Display-style "abs(z) < 15 m" without surrounding external prose must fail closed (not silently drop 'm' or multiply)
        y = 120.0
        gs_disp = [
            _g("b1", "|", 60.0, y, w=2.8, font_name="CMSY10"),
            _g("z", "z", 63.0, y, w=4.6, font_name="CMMI10"),
            _g("b2", "|", 68.0, y, w=2.8, font_name="CMSY10"),
            _g("lt", "<", 74.5, y, w=7.5, font_name="CMMI10"),
            _g("d1", "1", 85.5, y, w=5.0, font_name="CMR10"),
            _g("d5", "5", 90.5, y, w=5.0, font_name="CMR10"),
            _g("um", "m", 98.5, y, w=8.0, font_name="CMR10"),
        ]
        r_disp = extract_math_from_normalized_page(NormalizedPageGeometry(metadata=_meta(), glyphs=tuple(gs_disp), vector_lines=()))
        self.assertEqual([r for r in r_disp.regions if r.outcome == DecisionOutcome.ACCEPTED.value], [])
        self.assertTrue(any(r.uncertainty_reason in ("unit_boundary_ambiguity", "unresolved_symbol_role") for r in r_disp.regions))

        # Parenthesized "(T approx 300 K)" in prose -> fail closed with full source preserved
        gs_paren = (
            _word("q1", "between", 40.0, y)
            + [
                _g("op", "(", 80.0, y, w=3.2, font_name="CMR10"),
                _g("T", "T", 83.4, y, w=6.0, font_name="CMMI10"),
                _g("ap", "≈", 92.0, y, w=7.0, font_name="CMSY10"),
                _g("n3", "3", 101.5, y, w=5.0, font_name="CMR10"),
                _g("n0a", "0", 106.5, y, w=5.0, font_name="CMR10"),
                _g("n0b", "0", 111.5, y, w=5.0, font_name="CMR10"),
                _g("uK", "K", 119.5, y, w=7.0, font_name="CMR10"),
                _g("cp", ")", 126.5, y, w=3.2, font_name="CMR10"),
                _g("cm", ",", 129.8, y, w=2.8, font_name="CMR10"),
            ]
            + _word("q2", "where", 136.5, y)
        )
        r_paren = extract_math_from_normalized_page(NormalizedPageGeometry(metadata=_meta(), glyphs=tuple(gs_paren), vector_lines=()))
        self.assertEqual([r for r in r_paren.regions if r.outcome == DecisionOutcome.ACCEPTED.value], [])
        self.assertTrue(any(r.uncertainty_reason == "unit_boundary_ambiguity" for r in r_paren.regions))

    def test_03_catA_compound_multi_letter_and_degree_units_fail_closed_preserving_source(self) -> None:
        y = 140.0
        cases = [
            # v = 20 m/s
            (
                _word("c1", "speed", 40.0, y)
                + [
                    _g("v", "v", 70.0, y, w=5.0, font_name="CMMI10"),
                    _g("eq", "=", 78.0, y, w=7.0, font_name="CMR10"),
                    _g("d2", "2", 88.0, y, w=5.0, font_name="CMR10"),
                    _g("d0", "0", 93.0, y, w=5.0, font_name="CMR10"),
                    _g("m", "m", 102.0, y, w=8.0, font_name="CMR10"),
                    _g("sl", "/", 110.2, y, w=4.5, font_name="CMR10"),
                    _g("s", "s", 114.9, y, w=4.2, font_name="CMR10"),
                ]
                + _word("c2", "above", 123.5, y),
                "20m/s",
                DecisionOutcome.AMBIGUOUS.value,
            ),
            # f = 3.5 Hz
            (
                _word("f1", "rate", 40.0, y)
                + [
                    _g("f", "f", 65.0, y, w=5.0, font_name="CMMI10"),
                    _g("eq", "=", 73.0, y, w=7.0, font_name="CMR10"),
                    _g("n3", "3", 83.0, y, w=5.0, font_name="CMR10"),
                    _g("dt", ".", 88.0, y, w=2.5, font_name="CMR10"),
                    _g("n5", "5", 90.5, y, w=5.0, font_name="CMR10"),
                    _g("H", "H", 99.5, y, w=6.8, font_name="CMR10"),
                    _g("z", "z", 106.3, y, w=4.5, font_name="CMR10"),
                ]
                + _word("f2", "below", 115.0, y),
                "3.5Hz",
                DecisionOutcome.AMBIGUOUS.value,
            ),
            # T = 25 °C
            (
                _word("t1", "at", 40.0, y)
                + [
                    _g("T", "T", 55.0, y, w=6.0, font_name="CMMI10"),
                    _g("eq", "=", 64.0, y, w=7.0, font_name="CMR10"),
                    _g("n2", "2", 74.0, y, w=5.0, font_name="CMR10"),
                    _g("n5", "5", 79.0, y, w=5.0, font_name="CMR10"),
                    _g("deg", "°", 88.0, y, w=4.0, font_name="CMR10"),
                    _g("C", "C", 92.2, y, w=6.5, font_name="CMR10"),
                ]
                + _word("t2", "under", 103.0, y),
                "°C",
                DecisionOutcome.UNSUPPORTED_STRUCTURE.value,
            ),
            # a = 9.81 m/s²
            (
                _word("g1", "using", 40.0, y)
                + [
                    _g("a", "a", 70.0, y, w=5.2, font_name="CMMI10"),
                    _g("eq", "=", 78.2, y, w=7.0, font_name="CMR10"),
                    _g("n9", "9", 88.2, y, w=5.0, font_name="CMR10"),
                    _g("dt", ".", 93.2, y, w=2.5, font_name="CMR10"),
                    _g("n8", "8", 95.7, y, w=5.0, font_name="CMR10"),
                    _g("n1", "1", 100.7, y, w=5.0, font_name="CMR10"),
                    _g("m", "m", 109.7, y, w=8.0, font_name="CMR10"),
                    _g("sl", "/", 117.8, y, w=4.5, font_name="CMR10"),
                    _g("s", "s", 122.4, y, w=4.2, font_name="CMR10"),
                    _g("sq", "2", 126.7, y - 2.5, w=3.8, fs=7.0, font_name="CMR7", baseline_y=y + 5.0),
                ]
                + _word("g2", "here", 135.0, y),
                "m/s2",
                DecisionOutcome.AMBIGUOUS.value,
            ),
            # x = 20 cm, y = 5 kg, t = 10 s
            (
                _word("x1", "sets", 40.0, y)
                + [
                    _g("x", "x", 65.0, y, w=5.5, font_name="CMMI10"),
                    _g("eq", "=", 73.5, y, w=7.0, font_name="CMR10"),
                    _g("n2", "2", 83.5, y, w=5.0, font_name="CMR10"),
                    _g("n0", "0", 88.5, y, w=5.0, font_name="CMR10"),
                    _g("c", "c", 97.5, y, w=4.2, font_name="CMR10"),
                    _g("m", "m", 101.7, y, w=8.0, font_name="CMR10"),
                ]
                + _word("x2", "next", 114.0, y),
                "20cm",
                DecisionOutcome.AMBIGUOUS.value,
            ),
        ]
        for glyphs, expected_substr, expected_out in cases:
            res = extract_math_from_normalized_page(NormalizedPageGeometry(metadata=_meta(), glyphs=tuple(glyphs), vector_lines=()))
            self.assertEqual([r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value], [], expected_substr)
            non_acc = [r for r in res.regions if expected_substr in (r.source_text or "")]
            self.assertEqual(len(non_acc), 1, expected_substr)
            self.assertEqual(non_acc[0].outcome, expected_out)
            self.assertEqual(non_acc[0].uncertainty_reason, "unit_boundary_ambiguity")

    def test_04_catB_variables_resembling_units_preserved_and_ambiguous_separated(self) -> None:
        # m = 5, E = m c^2, m + x = 10, 4 N_alpha, 2m + 1 MUST all reconstruct faithfully
        y = 100.0
        var_cases = [
            (
                "m = 5",
                [
                    _g("m", "m", 50.0, y, w=8.0, font_name="CMMI10"),
                    _g("eq", "=", 61.0, y, w=7.0, font_name="CMR10"),
                    _g("d5", "5", 71.0, y, w=5.0, font_name="CMR10"),
                ],
                "m = 5",
            ),
            (
                "m + x = 10",
                [
                    _g("m", "m", 50.0, y, w=8.0, font_name="CMMI10"),
                    _g("pl", "+", 60.5, y, w=7.0, font_name="CMR10"),
                    _g("x", "x", 70.0, y, w=5.5, font_name="CMMI10"),
                    _g("eq", "=", 78.5, y, w=7.0, font_name="CMR10"),
                    _g("d1", "1", 88.5, y, w=5.0, font_name="CMR10"),
                    _g("d0", "0", 93.5, y, w=5.0, font_name="CMR10"),
                ],
                "m + x = 10",
            ),
            (
                "E = m c^2",
                [
                    _g("E", "E", 50.0, y, w=6.8, font_name="CMMI10"),
                    _g("eq", "=", 60.0, y, w=7.0, font_name="CMR10"),
                    _g("m", "m", 70.0, y, w=8.0, font_name="CMMI10"),
                    _g("c", "c", 78.6, y, w=4.5, font_name="CMMI10"),
                    _g("sq", "2", 83.2, y - 2.5, w=3.8, fs=7.0, font_name="CMR7", baseline_y=y + 5.0),
                ],
                "E = m c^2",
            ),
            (
                "2m + 1",
                [
                    _g("d2", "2", 50.0, y, w=5.0, font_name="CMR10"),
                    _g("m", "m", 55.6, y, w=8.0, font_name="CMMI10"),
                    _g("pl", "+", 66.0, y, w=7.0, font_name="CMR10"),
                    _g("d1", "1", 75.5, y, w=5.0, font_name="CMR10"),
                ],
                "2 m + 1",
            ),
            (
                "N = 4 N_alpha",
                [
                    _g("N0", "N", 50.0, y, w=7.5, font_name="CMMI10"),
                    _g("eq", "=", 60.5, y, w=7.0, font_name="CMR10"),
                    _g("d4", "4", 70.5, y, w=5.0, font_name="CMR10"),
                    _g("N1", "N", 76.2, y, w=7.5, font_name="CMMI10"),
                    _g("al", "α", 84.0, y + 3.5, w=4.8, fs=7.0, font_name="CMMI7"),
                ],
                "N = 4 N_alpha",
            ),
        ]
        for label, glyphs, expected in var_cases:
            res = extract_math_from_normalized_page(NormalizedPageGeometry(metadata=_meta(), glyphs=tuple(glyphs), vector_lines=()))
            acc = [r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
            self.assertEqual(len(acc), 1, label)
            self.assertEqual(acc[0].typst_output, expected, label)

        # Ambiguous "x = 10 m" (display / no prose contrast) & "a = 2 s" (wide gap) MUST fail closed
        for label, glyphs in [
            (
                "x = 10 m",
                [
                    _g("x", "x", 50.0, y, w=5.5, font_name="CMMI10"),
                    _g("eq", "=", 58.5, y, w=7.0, font_name="CMR10"),
                    _g("n1", "1", 68.5, y, w=5.0, font_name="CMR10"),
                    _g("n0", "0", 73.5, y, w=5.0, font_name="CMR10"),
                    _g("um", "m", 82.0, y, w=8.0, font_name="CMR10"),
                ],
            ),
            (
                "a = 2 s",
                [
                    _g("a", "a", 50.0, y, w=5.2, font_name="CMMI10"),
                    _g("eq", "=", 58.2, y, w=7.0, font_name="CMR10"),
                    _g("n2", "2", 68.2, y, w=5.0, font_name="CMR10"),
                    _g("us", "s", 76.8, y, w=4.2, font_name="CMMI10"),
                ],
            ),
        ]:
            res = extract_math_from_normalized_page(NormalizedPageGeometry(metadata=_meta(), glyphs=tuple(glyphs), vector_lines=()))
            self.assertEqual([r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value], [], label)
            self.assertTrue(
                any(r.uncertainty_reason in ("unit_boundary_ambiguity", "unresolved_symbol_role") for r in res.regions),
                label,
            )

    def test_05_real_pdf_stage12_holdout_2511_fixed_and_geometry_preserved(self) -> None:
        if not Path("/sdcard/Download/2511.14590v1.pdf").exists():
            self.skipTest("Local PDFs unavailable")

        with fitz.open("/sdcard/Download/2511.14590v1.pdf") as doc:
            r_2511 = extract_math_from_page(doc[24], page_number=25)
        hit = [r for r in r_2511.regions if r.typst_output == "abs(z) < 15"]
        self.assertEqual(len(hit), 1)
        self.assertEqual(hit[0].outcome, DecisionOutcome.ACCEPTED.value)
        self.assertTrue(any(d.validation_status == "excluded_external_prose_unit" for d in hit[0].decisions))

        with fitz.open("/sdcard/Download/s42005-022-00881-8.pdf") as doc:
            r_sp = extract_math_from_page(doc[2], page_number=3)
        t300 = [r for r in r_sp.regions if "(T≈300K)" in (r.source_text or "")]
        self.assertTrue(t300)
        self.assertEqual(t300[0].outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(t300[0].uncertainty_reason, "unit_boundary_ambiguity")

        with fitz.open("/sdcard/Download/p196.pdf") as doc:
            r_p196 = extract_math_from_page(doc[3], page_number=4)
        typs = {r.typst_output for r in r_p196.regions if r.outcome == DecisionOutcome.ACCEPTED.value}
        self.assertIn("N_alpha = 10", typs)
        self.assertIn("gamma = 2.2", typs)
        self.assertNotIn('b italic(".")', typs)


if __name__ == "__main__":
    unittest.main()
