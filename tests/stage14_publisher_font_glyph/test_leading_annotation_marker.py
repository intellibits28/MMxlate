"""Stage 14 tests for leading annotation/footnote markers vs valid mathematical operators."""

from __future__ import annotations

import unittest

from processors.math_extraction_poc.builder import extract_math_from_normalized_page
from processors.math_extraction_poc.geometry import normalize_page_geometry
from processors.math_extraction_poc.models import DecisionOutcome, GlyphBox
from processors.math_extraction_poc.semantic_boundary import analyze_leading_annotation_marker


class LeadingAnnotationMarkerTests(unittest.TestCase):
    def test_01_prose_font_leading_asterisk_before_p_inequality_is_excluded(self) -> None:
        raw_glyphs: list[GlyphBox] = []
        x = 280.0
        for wi, word in enumerate(("for", "significance", "correction", "and")):
            for ci, ch in enumerate(word):
                raw_glyphs.append(
                    GlyphBox(f"pw{wi}_{ci}", ch, (x, 423.1, x + 3.8, 430.1), 428.5, 6.97, "AdvOT118e7927", 4, explicit_space_before=(wi > 0 and ci == 0))
                )
                x += 3.8
            x += 2.35
        raw_glyphs.extend(
            [
                GlyphBox("g3", "*", (x, 423.1, x + 3.85, 430.1), 428.5, 6.97, "AdvOT118e7927", 4, explicit_space_before=True),
                GlyphBox("g4", "P", (x + 3.85, 423.1, x + 7.7, 430.1), 428.5, 6.97, "AdvOTffbb85e5.I", 4),
                GlyphBox("g5", "<", (x + 10.0, 422.9, x + 14.7, 429.9), 428.5, 6.97, "AdvOTd877c31c", 4, explicit_space_before=True),
                GlyphBox("g6", "0", (x + 17.0, 423.1, x + 20.8, 430.1), 428.5, 6.97, "AdvOT118e7927", 4, explicit_space_before=True),
                GlyphBox("g7", ".", (x + 20.8, 423.1, x + 22.7, 430.1), 428.5, 6.97, "AdvOT118e7927", 4),
                GlyphBox("g8", "0", (x + 22.7, 423.1, x + 26.5, 430.1), 428.5, 6.97, "AdvOT118e7927", 4),
                GlyphBox("g9", "5", (x + 26.5, 423.1, x + 30.4, 430.1), 428.5, 6.97, "AdvOT118e7927", 4),
            ]
        )
        tx = x + 32.8
        for wi, word in enumerate(("after", "correction")):
            for ci, ch in enumerate(word):
                raw_glyphs.append(
                    GlyphBox(f"tw{wi}_{ci}", ch, (tx, 423.1, tx + 3.8, 430.1), 428.5, 6.97, "AdvOT118e7927", 4, explicit_space_before=True if ci == 0 else False)
                )
                tx += 3.8
            tx += 2.35
        norm = normalize_page_geometry(raw_glyphs, [], page_number=1)
        res = extract_math_from_normalized_page(norm)
        accepted = [r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0].typst_output, "P < 0.05")
        self.assertNotIn("*", accepted[0].typst_output or "")

    def test_02_interior_asterisk_and_superscript_asterisk_preserved(self) -> None:
        raw_glyphs = [
            GlyphBox("m0", "a", (40.0, 100.0, 46.0, 110.0), 108.0, 10.0, "CMMI10", 6),
            GlyphBox("m1", "*", (49.0, 100.0, 54.0, 110.0), 108.0, 10.0, "CMSY10", 4, explicit_space_before=True),
            GlyphBox("m2", "b", (57.0, 100.0, 63.0, 110.0), 108.0, 10.0, "CMMI10", 6, explicit_space_before=True),
        ]
        kept, dec, outcome = analyze_leading_annotation_marker(raw_glyphs, raw_glyphs, 10.0, set())
        self.assertEqual(outcome, "keep")
        self.assertIsNone(dec)
        self.assertEqual([g.glyph_id for g in kept], ["m0", "m1", "m2"])

        sup_glyphs = [
            GlyphBox("s0", "x", (40.0, 100.0, 46.0, 110.0), 108.0, 10.0, "CMMI10", 6),
            GlyphBox("s1", "*", (46.5, 96.0, 50.0, 102.0), 101.0, 7.0, "CMSY7", 4),
        ]
        norm = normalize_page_geometry(sup_glyphs, [], page_number=1)
        res = extract_math_from_normalized_page(norm)
        self.assertEqual(len(res.regions), 1)
        self.assertNotEqual(res.regions[0].uncertainty_reason, "leading_marker_role_ambiguous")

    def test_03_math_font_leading_asterisk_fails_closed_as_ambiguous(self) -> None:
        reg = [
            GlyphBox("g1", "*", (50.0, 100.0, 55.0, 110.0), 108.0, 10.0, "CMSY10", 4, explicit_space_before=True),
            GlyphBox("g2", "P", (55.5, 100.0, 61.0, 110.0), 108.0, 10.0, "CMMI10", 6),
        ]
        band = [
            GlyphBox("b0", "d", (40.0, 100.0, 46.0, 110.0), 108.0, 10.0, "CMR10", 4),
            *reg,
        ]
        kept, dec, outcome = analyze_leading_annotation_marker(reg, band, 10.0, {"b0"}, word_space=3.5)
        self.assertEqual(outcome, "ambiguous")
        self.assertIsNotNone(dec)
        self.assertEqual(dec.outcome, DecisionOutcome.AMBIGUOUS.value)
        self.assertEqual(dec.uncertainty_reason, "leading_marker_role_ambiguous")
        self.assertEqual([g.glyph_id for g in kept], ["g1", "g2"])

    def test_04_unicode_u2217_untouched_and_dagger_trimmed(self) -> None:
        ast_op = [
            GlyphBox("u0", "\u2217", (50.0, 100.0, 55.0, 110.0), 108.0, 10.0, "MTSY", 4, explicit_space_before=True),
            GlyphBox("u1", "x", (56.0, 100.0, 61.0, 110.0), 108.0, 10.0, "MinionPro-It", 4),
        ]
        _, dec_u, out_u = analyze_leading_annotation_marker(ast_op, ast_op, 10.0, set())
        self.assertEqual(out_u, "keep")
        self.assertIsNone(dec_u)

        dag = [
            GlyphBox("d0", "\u2020", (50.0, 100.0, 54.0, 110.0), 108.0, 9.0, "AdvOTf9433e2d", 4, explicit_space_before=True),
            GlyphBox("d1", "x", (54.5, 100.0, 59.5, 110.0), 108.0, 9.0, "AdvOTce71c481.I", 4),
        ]
        kept_d, dec_d, out_d = analyze_leading_annotation_marker(dag, dag, 9.0, set())
        self.assertEqual(out_d, "exclude_leading_marker")
        self.assertIsNotNone(dec_d)
        self.assertEqual(dec_d.validation_status, "excluded_leading_annotation_marker")
        self.assertEqual([g.glyph_id for g in kept_d], ["d1"])


if __name__ == "__main__":
    unittest.main()
