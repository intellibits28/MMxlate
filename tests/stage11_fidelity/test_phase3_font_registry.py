"""Phase 3 tests: evidence-based font and glyph capability registry."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import pymupdf as fitz

from processors.math_extraction_poc import (
    FONT_CAPABILITY_REGISTRY,
    CapabilityStatus,
    DecisionOutcome,
    GlyphBox,
    MathRegionCandidate,
    build_expression_for_region,
    decode_math_glyph,
    export_registry_dict,
    extract_math_from_page,
    is_dedicated_math_font,
    is_unsupported_symbol_font,
    lookup_font_capability,
    lookup_verified_glyph_mapping,
    normalize_font_name,
)


def _reg_glyph(gid: str, text: str, x0: float, font_name: str) -> GlyphBox:
    return GlyphBox(
        glyph_id=gid,
        text=text,
        bbox=(x0, 100.0, x0 + 6.0, 110.0),
        baseline_y=108.0,
        font_size=10.0,
        font_name=font_name,
        page_number=1,
        source_text=text,
    )


class Phase3FontRegistryTests(unittest.TestCase):
    def test_01_registry_provenance_and_deterministic_lookup(self) -> None:
        self.assertGreaterEqual(len(FONT_CAPABILITY_REGISTRY), 10)
        for entry in FONT_CAPABILITY_REGISTRY:
            self.assertIn(entry.capability_status, {s.value for s in CapabilityStatus})
            for rec in entry.glyph_mappings:
                self.assertTrue(rec.source_pdf)
                self.assertTrue(rec.font_name)
                self.assertTrue(rec.codepoint)
                self.assertTrue(rec.expected_symbol)
                self.assertTrue(rec.evidence_method)
                self.assertTrue(rec.test_case_id)

        self.assertEqual(normalize_font_name("ABCDEF+Rpxmi"), "rpxmi")
        self.assertEqual(normalize_font_name("HBIGSG+CMEX10"), "cmex10")
        self.assertEqual(export_registry_dict(), export_registry_dict())

    def test_02_font_classification_not_fooled_by_subset_or_text_variants(self) -> None:
        self.assertTrue(is_dedicated_math_font("ABCDEF+Rpxmi"))
        self.assertTrue(is_dedicated_math_font("HBIGSG+CMEX10"))
        self.assertTrue(is_dedicated_math_font("TeXGyreTermesMath-Regular"))
        self.assertFalse(is_dedicated_math_font("ABCDEF+TeXGyreTermesX-Regular"))
        self.assertFalse(is_dedicated_math_font("STIXTwoText-Regular"))
        self.assertFalse(is_dedicated_math_font("TimesNewRomanPSMT"))
        self.assertFalse(is_dedicated_math_font("CompletelyUnknownFont-XYZ"))
        self.assertIsNone(lookup_font_capability("CompletelyUnknownFont-XYZ"))

    def test_03_rpxmi_micro_sign_verified_while_unknown_or_prose_font_rejected(self) -> None:
        rec = lookup_verified_glyph_mapping("ABCDEF+Rpxmi", "\u00b5")
        self.assertIsNotNone(rec)
        self.assertEqual(rec.expected_symbol, "mu")
        self.assertEqual(decode_math_glyph("\u00b5", "Rpxmi"), ("mu", "italic"))

        # Unknown or non-Rpxmi font with U+00B5 must fail closed (no silent substitution)
        self.assertIsNone(lookup_verified_glyph_mapping("TimesNewRomanPSMT", "\u00b5"))
        self.assertIsNone(lookup_verified_glyph_mapping("UnknownFont", "\u00b5"))

        bad_reg = MathRegionCandidate(
            region_id="unk_mu",
            page_number=1,
            column_index=0,
            bbox=(10.0, 100.0, 20.0, 110.0),
            glyphs=(_reg_glyph("g1", "\u00b5", 10.0, "UnknownCustomFont"),),
            vector_lines=(),
            source_text="\u00b5",
            is_inline=True,
        )
        res_bad = build_expression_for_region(bad_reg, 10.0, 612.0)
        self.assertEqual(res_bad.outcome, DecisionOutcome.UNSUPPORTED_STRUCTURE.value)
        self.assertEqual(res_bad.source_text, "\u00b5")

        good_reg = MathRegionCandidate(
            region_id="rpx_N",
            page_number=1,
            column_index=0,
            bbox=(10.0, 100.0, 48.0, 110.0),
            glyphs=(
                _reg_glyph("g1", "N", 10.0, "URWPalladioL-Ital"),
                _reg_glyph("g2", "(", 17.0, "CMR10"),
                _reg_glyph("g3", "\u00b5", 22.0, "Rpxmi"),
                _reg_glyph("g4", ",", 28.0, "URWPalladioL-Roma"),
                _reg_glyph("g5", "\u03c3", 33.0, "Rpxmi"),
                _reg_glyph("g6", ")", 40.0, "CMR10"),
            ),
            vector_lines=(),
            source_text="N(\u00b5,\u03c3)",
            is_inline=True,
        )
        res_good = build_expression_for_region(good_reg, 10.0, 612.0)
        self.assertEqual(res_good.outcome, DecisionOutcome.ACCEPTED.value)
        self.assertEqual(res_good.typst_output, "N(mu, sigma)")

    def test_04_unsupported_publisher_fonts_blocked_and_real_sensors_p8(self) -> None:
        self.assertTrue(is_unsupported_symbol_font("Pxex", "q"))
        self.assertTrue(is_unsupported_symbol_font("AdvTT99c", "_"))
        self.assertTrue(is_unsupported_symbol_font("AdvP4C4E46", "Z"))
        self.assertTrue(is_unsupported_symbol_font("AdvMacMthSyN", "a"))
        self.assertTrue(is_unsupported_symbol_font("PI_chars_2", "a"))

        pdf_path = Path("/sdcard/Download/sensors-20-04799.pdf")
        if pdf_path.exists():
            with fitz.open(str(pdf_path)) as doc:
                res = extract_math_from_page(doc[7], page_number=8)
                n_hits = [r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value and r.typst_output == "N(mu, sigma)"]
                self.assertEqual(len(n_hits), 1)
                # Ensure radical expression sigma/sqrt(n) stays UNSUPPORTED_STRUCTURE, never silently sigma / n
                self.assertFalse(
                    any(r.outcome == DecisionOutcome.ACCEPTED.value and r.typst_output == "sigma / n" for r in res.regions),
                    "sigma / sqrt(n) must never silently drop radical sign",
                )


if __name__ == "__main__":
    unittest.main()
