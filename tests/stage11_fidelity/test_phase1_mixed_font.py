"""Phase 1 tests: mixed-font inline mathematical reconstruction across all 10 required cases."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import pymupdf as fitz

from processors.math_extraction_poc import (
    DecisionOutcome,
    GlyphBox,
    NormalizedPageGeometry,
    PageGeometryMetadata,
    extract_math_from_normalized_page,
    extract_math_from_page,
)
from processors.math_ir import BinaryOpNode, NumberNode, RelationNode, ScriptNode, SymbolNode


def _g(
    gid: str,
    text: str,
    x0: float,
    y0: float = 100.0,
    *,
    w: float = 6.0,
    h: float = 10.0,
    baseline_y: float | None = None,
    font_size: float = 10.0,
    font_name: str = "TimesNewRomanPSMT",
) -> GlyphBox:
    return GlyphBox(
        glyph_id=gid,
        text=text,
        bbox=(x0, y0, x0 + w, y0 + h),
        baseline_y=baseline_y if baseline_y is not None else (y0 + h - 2.0),
        font_size=font_size,
        font_name=font_name,
        page_number=1,
        source_text=text,
    )


def _norm(glyphs: list[GlyphBox]) -> NormalizedPageGeometry:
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
    return NormalizedPageGeometry(metadata=meta, glyphs=tuple(glyphs), vector_lines=())


def _prose_line(words_and_tokens: list[tuple[str, str, float]], *, y0: float = 100.0, prefix: str = "t") -> list[GlyphBox]:
    glyphs: list[GlyphBox] = []
    x = 50.0
    seq = 0
    for txt, font_name, fs in words_and_tokens:
        if txt == " ":
            x += 4.5
            continue
        for ch in txt:
            w = 5.5 * (fs / 10.0)
            by = (y0 + fs - 2.0) if fs >= 9.0 else (y0 + 11.0 if seq > 0 else y0 + fs)
            glyphs.append(_g(f"{prefix}_{seq}", ch, x, y0=y0, w=w, h=fs, baseline_y=by, font_size=fs, font_name=font_name))
            x += w + 0.4
            seq += 1
    return glyphs


class Phase1MixedFontTests(unittest.TestCase):
    def test_01_tau_eq_0_three_fonts_synthetic_and_real_pdf(self) -> None:
        glyphs = _prose_line(
            [
                ("points", "URWPalladioL-Roma", 10.0),
                (" ", "URWPalladioL-Roma", 10.0),
                ("at", "URWPalladioL-Roma", 10.0),
                (" ", "URWPalladioL-Roma", 10.0),
                ("time", "URWPalladioL-Roma", 10.0),
                (" ", "URWPalladioL-Roma", 10.0),
                ("τ", "Rpxmi", 10.0),
                ("=", "CMR10", 10.0),
                ("0", "URWPalladioL-Roma", 10.0),
                (",", "URWPalladioL-Roma", 10.0),
                (" ", "URWPalladioL-Roma", 10.0),
                ("and", "URWPalladioL-Roma", 10.0),
                (" ", "URWPalladioL-Roma", 10.0),
                ("others", "URWPalladioL-Roma", 10.0),
            ]
        )
        res = extract_math_from_normalized_page(_norm(glyphs))
        accepted = [r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0].typst_output, "tau = 0")
        self.assertIsInstance(accepted[0].expression.root, RelationNode)

        pdf_path = Path("/sdcard/Download/sensors-20-04799.pdf")
        if pdf_path.exists():
            with fitz.open(str(pdf_path)) as doc:
                p11 = extract_math_from_page(doc[10], page_number=11)
                hits = [r for r in p11.regions if r.outcome == DecisionOutcome.ACCEPTED.value and r.typst_output == "tau = 0"]
                self.assertGreaterEqual(len(hits), 2, f"Expected >=2 'tau = 0' on sensors p11; got {[(r.typst_output, r.source_text) for r in p11.regions if r.is_inline]}")

    def test_02_x_eq_1_mixed_ordinary_and_math_fonts(self) -> None:
        glyphs = _prose_line(
            [
                ("where", "TimesNewRomanPSMT", 10.0),
                (" ", "TimesNewRomanPSMT", 10.0),
                ("x", "CMMI10", 10.0),
                ("=", "TimesNewRomanPSMT", 10.0),
                ("1", "TimesNewRomanPSMT", 10.0),
                (" ", "TimesNewRomanPSMT", 10.0),
                ("denotes", "TimesNewRomanPSMT", 10.0),
                (" ", "TimesNewRomanPSMT", 10.0),
                ("start", "TimesNewRomanPSMT", 10.0),
            ]
        )
        res = extract_math_from_normalized_page(_norm(glyphs))
        accepted = [r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertEqual([r.typst_output for r in accepted], ["x = 1"])

    def test_03_y1_eq_z2_mixed_font_scripts_and_operator(self) -> None:
        # Subscript digits at lower baseline in CMR7, base letters in CMMI10, '=' in TimesNewRomanPSMT
        glyphs = [
            _g("p1", "let", 30.0, w=15.0, font_name="TimesNewRomanPSMT"),
            _g("y", "y", 55.0, y0=100.0, baseline_y=108.0, font_name="CMMI10"),
            _g("1", "1", 62.0, y0=104.0, h=7.0, baseline_y=110.5, font_size=7.0, font_name="CMR7"),
            _g("eq", "=", 70.0, y0=100.0, baseline_y=108.0, font_name="TimesNewRomanPSMT"),
            _g("z", "z", 80.0, y0=100.0, baseline_y=108.0, font_name="CMMI10"),
            _g("2", "2", 87.0, y0=104.0, h=7.0, baseline_y=110.5, font_size=7.0, font_name="CMR7"),
            _g("p2", "hold", 105.0, w=18.0, font_name="TimesNewRomanPSMT"),
            _g("p3", "always", 130.0, w=25.0, font_name="TimesNewRomanPSMT"),
        ]
        res = extract_math_from_normalized_page(_norm(glyphs))
        accepted = [r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertEqual([r.typst_output for r in accepted], ["y_1 = z_2"])
        root = accepted[0].expression.root
        self.assertIsInstance(root, RelationNode)
        self.assertIsInstance(root.left, ScriptNode)
        self.assertIsInstance(root.right, ScriptNode)

    def test_04_greek_symbol_with_ordinary_font_digit(self) -> None:
        glyphs = _prose_line(
            [
                ("with", "URWPalladioL-Roma", 10.0),
                (" ", "URWPalladioL-Roma", 10.0),
                ("2", "URWPalladioL-Roma", 10.0),
                ("σ", "Rpxmi", 10.0),
                ("+", "CMR10", 10.0),
                ("1", "URWPalladioL-Roma", 10.0),
                (" ", "URWPalladioL-Roma", 10.0),
                ("bounds", "URWPalladioL-Roma", 10.0),
                (" ", "URWPalladioL-Roma", 10.0),
                ("error", "URWPalladioL-Roma", 10.0),
            ]
        )
        res = extract_math_from_normalized_page(_norm(glyphs))
        accepted = [r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertEqual([r.typst_output for r in accepted], ["2 sigma + 1"])

    def test_05_math_variable_embedded_in_sentence(self) -> None:
        glyphs = _prose_line(
            [
                ("when", "TimesNewRomanPSMT", 10.0),
                (" ", "TimesNewRomanPSMT", 10.0),
                ("σ", "Rpxmi", 10.0),
                (" ", "TimesNewRomanPSMT", 10.0),
                ("varies", "TimesNewRomanPSMT", 10.0),
                (" ", "TimesNewRomanPSMT", 10.0),
                ("across", "TimesNewRomanPSMT", 10.0),
                (" ", "TimesNewRomanPSMT", 10.0),
                ("trials", "TimesNewRomanPSMT", 10.0),
            ]
        )
        res = extract_math_from_normalized_page(_norm(glyphs))
        accepted = [r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertEqual([r.typst_output for r in accepted], ["sigma"])

    def test_06_multiple_inline_expressions_in_one_paragraph(self) -> None:
        line1 = _prose_line(
            [
                ("assume", "TimesNewRomanPSMT", 10.0),
                (" ", "TimesNewRomanPSMT", 10.0),
                ("x", "CMMI10", 10.0),
                ("=", "CMR10", 10.0),
                ("1", "TimesNewRomanPSMT", 10.0),
                (" ", "TimesNewRomanPSMT", 10.0),
                ("and", "TimesNewRomanPSMT", 10.0),
                (" ", "TimesNewRomanPSMT", 10.0),
                ("also", "TimesNewRomanPSMT", 10.0),
                (" ", "TimesNewRomanPSMT", 10.0),
                ("y", "CMMI10", 10.0),
                ("=", "CMR10", 10.0),
                ("2", "TimesNewRomanPSMT", 10.0),
                (" ", "TimesNewRomanPSMT", 10.0),
                ("hold", "TimesNewRomanPSMT", 10.0),
            ],
            y0=100.0,
            prefix="a",
        )
        res = extract_math_from_normalized_page(_norm(line1))
        accepted = [r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertEqual([r.typst_output for r in accepted], ["x = 1", "y = 2"])

    def test_07_adjacent_ordinary_prose_article_not_absorbed(self) -> None:
        glyphs = _prose_line(
            [
                ("follow", "URWPalladioL-Roma", 10.0),
                (" ", "URWPalladioL-Roma", 10.0),
                ("a", "URWPalladioL-Roma", 10.0),
                (" ", "URWPalladioL-Roma", 10.0),
                ("normal", "URWPalladioL-Roma", 10.0),
                (" ", "URWPalladioL-Roma", 10.0),
                ("distribution", "URWPalladioL-Roma", 10.0),
                (" ", "URWPalladioL-Roma", 10.0),
                ("σ", "Rpxmi", 10.0),
                (" ", "URWPalladioL-Roma", 10.0),
                ("with", "URWPalladioL-Roma", 10.0),
                (" ", "URWPalladioL-Roma", 10.0),
                ("variance", "URWPalladioL-Roma", 10.0),
            ]
        )
        res = extract_math_from_normalized_page(_norm(glyphs))
        accepted = [r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertEqual([r.typst_output for r in accepted], ["sigma"])

    def test_08_mixed_font_ambiguous_baseline_alignment_flagged(self) -> None:
        glyphs = [
            _g("w1", "let", 30.0, w=15.0, font_name="TimesNewRomanPSMT"),
            _g("tau", "τ", 55.0, y0=100.0, baseline_y=108.0, font_size=10.0, font_name="Rpxmi"),
            _g("eq", "=", 64.0, y0=100.0, baseline_y=108.0, font_size=10.0, font_name="CMR10"),
            # Full-size digit shifted vertically by 6.0pt (ambiguous between inline and script)
            _g("zero", "0", 72.0, y0=94.0, baseline_y=102.0, font_size=10.0, font_name="TimesNewRomanPSMT"),
            _g("w2", "hold", 95.0, w=18.0, font_name="TimesNewRomanPSMT"),
            _g("w3", "today", 120.0, w=22.0, font_name="TimesNewRomanPSMT"),
        ]
        res = extract_math_from_normalized_page(_norm(glyphs))
        self.assertEqual(len(res.regions), 1)
        self.assertEqual(res.regions[0].outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(res.regions[0].uncertainty_reason, "ambiguous_mixed_font_baseline_alignment")
        self.assertIn("τ", res.regions[0].source_text)

    def test_09_missing_operand_or_dangling_operator_not_accepted(self) -> None:
        glyphs = _prose_line(
            [
                ("when", "TimesNewRomanPSMT", 10.0),
                (" ", "TimesNewRomanPSMT", 10.0),
                ("τ", "Rpxmi", 10.0),
                ("=", "CMR10", 10.0),
                (" ", "TimesNewRomanPSMT", 10.0),
                ("holds", "TimesNewRomanPSMT", 10.0),
                (" ", "TimesNewRomanPSMT", 10.0),
                ("always", "TimesNewRomanPSMT", 10.0),
            ]
        )
        res = extract_math_from_normalized_page(_norm(glyphs))
        self.assertEqual(len(res.regions), 1)
        self.assertNotEqual(res.regions[0].outcome, DecisionOutcome.ACCEPTED.value)
        self.assertEqual(res.regions[0].source_text, "τ=")

    def test_10_corrupted_or_unsupported_font_rejected_with_source_preserved(self) -> None:
        glyphs = _prose_line(
            [
                ("see", "TimesNewRomanPSMT", 10.0),
                (" ", "TimesNewRomanPSMT", 10.0),
                ("x", "CMMI10", 10.0),
                ("=", "CMR10", 10.0),
                ("_", "AdvTT3b", 10.0),
                (" ", "TimesNewRomanPSMT", 10.0),
                ("here", "TimesNewRomanPSMT", 10.0),
                (" ", "TimesNewRomanPSMT", 10.0),
                ("now", "TimesNewRomanPSMT", 10.0),
            ]
        )
        res = extract_math_from_normalized_page(_norm(glyphs))
        self.assertEqual(len(res.regions), 1)
        self.assertEqual(res.regions[0].outcome, DecisionOutcome.UNSUPPORTED_STRUCTURE.value)
        self.assertIn("_", res.regions[0].source_text)


if __name__ == "__main__":
    unittest.main()
