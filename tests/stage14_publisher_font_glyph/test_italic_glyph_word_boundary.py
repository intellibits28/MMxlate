"""Stage 14 tests for italic/upright style transitions and Failure A boundary isolation."""

from __future__ import annotations

import unittest

from processors.math_extraction_poc.builder import extract_math_from_normalized_page
from processors.math_extraction_poc.geometry import _identify_prose_barrier_ids, _is_italic_style, normalize_page_geometry
from processors.math_extraction_poc.models import DecisionOutcome, GlyphBox


class ItalicGlyphWordBoundaryTests(unittest.TestCase):
    def test_01_style_transition_helper_recognizes_publisher_italic_names(self) -> None:
        self.assertTrue(_is_italic_style(GlyphBox("a", "P", (0, 0, 5, 8), 8, 8.0, "AdvOTffbb85e5.I", font_flags=4)))
        self.assertTrue(_is_italic_style(GlyphBox("b", "x", (0, 0, 5, 8), 8, 9.5, "MinionPro-It", font_flags=4)))
        self.assertTrue(_is_italic_style(GlyphBox("c", "g", (0, 0, 5, 8), 8, 8.2, "HardingText-RegularItalic", font_flags=6)))
        self.assertFalse(_is_italic_style(GlyphBox("d", "x", (0, 0, 5, 8), 8, 9.5, "MinionPro-Regular", font_flags=4)))

    def test_02_failure_a_synthetic_reconstructs_full_lhs_never_truncated(self) -> None:
        # Synthetic replica of "We take the bare value g_0 = 2. Using the data" across space + italic transition.
        raw_glyphs: list[GlyphBox] = []
        x = 280.0
        for wi, word in enumerate(("We", "take", "the", "bare", "value")):
            for ci, ch in enumerate(word):
                g = GlyphBox(
                    f"pw{wi}_{ci}",
                    ch,
                    (x, 348.6, x + 4.2, 358.8),
                    356.5,
                    8.16,
                    "HardingText-Regular",
                    4,
                    explicit_space_before=(wi > 0 and ci == 0),
                )
                raw_glyphs.append(g)
                x += 4.2
            x += 1.02
        # Overwrite exact Failure A tail geometry starting right after 'value' (1.02pt gap)
        x_end_val = raw_glyphs[-1].x1
        gx = x_end_val + 1.02
        raw_glyphs.extend(
            [
                GlyphBox("g5", "g", (gx, 348.6, gx + 4.4, 358.8), 356.5, 8.16, "HardingText-RegularItalic", 6, explicit_space_before=True),
                GlyphBox("g6", "0", (gx + 4.4, 353.4, gx + 7.6, 359.5), 358.2, 4.90, "HardingText-Regular", 4),
                GlyphBox("g7", "=", (gx + 9.0, 348.6, gx + 13.7, 358.8), 356.5, 8.16, "HardingText-Regular", 4, explicit_space_before=True),
                GlyphBox("g8", "2", (gx + 15.1, 348.6, gx + 19.5, 358.8), 356.5, 8.16, "HardingText-Regular", 4, explicit_space_before=True),
                GlyphBox("g9", ".", (gx + 19.5, 348.6, gx + 21.7, 358.8), 356.5, 8.16, "HardingText-Regular", 4),
            ]
        )
        tx = gx + 22.8
        for wi, word in enumerate(("Using", "the", "data")):
            for ci, ch in enumerate(word):
                raw_glyphs.append(
                    GlyphBox(f"tw{wi}_{ci}", ch, (tx, 348.6, tx + 4.2, 358.8), 356.5, 8.16, "HardingText-Regular", 4, explicit_space_before=(ci == 0))
                )
                tx += 4.2
            tx += 1.02
        norm = normalize_page_geometry(raw_glyphs, [], page_number=1)
        res = extract_math_from_normalized_page(norm)
        accepted = [r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0].typst_output, "g_0 = 2")
        self.assertNotEqual(accepted[0].typst_output, "0 = 2")

    def test_03_italic_emphasis_word_remains_prose_barrier_regression(self) -> None:
        # Multi-letter italic emphasis ("note") must still form one barrier group and never turn into variables.
        band = [
            GlyphBox("w0", "n", (10.0, 90.0, 15.0, 100.0), 98.0, 9.0, "MinionPro-It", 6),
            GlyphBox("w1", "o", (15.0, 90.0, 19.5, 100.0), 98.0, 9.0, "MinionPro-It", 6),
            GlyphBox("w2", "t", (19.5, 90.0, 22.5, 100.0), 98.0, 9.0, "MinionPro-It", 6),
            GlyphBox("w3", "e", (22.5, 90.0, 26.5, 100.0), 98.0, 9.0, "MinionPro-It", 6),
        ]
        barriers = _identify_prose_barrier_ids(band, 9.0)
        self.assertEqual(barriers, {"w0", "w1", "w2", "w3"})

    def test_04_style_transition_splits_without_space_between_upright_word_and_italic_var(self) -> None:
        band = [
            GlyphBox("u0", "f", (10.0, 90.0, 13.0, 100.0), 98.0, 9.0, "MinionPro-Regular", 4),
            GlyphBox("u1", "o", (13.0, 90.0, 17.5, 100.0), 98.0, 9.0, "MinionPro-Regular", 4),
            GlyphBox("u2", "r", (17.5, 90.0, 21.0, 100.0), 98.0, 9.0, "MinionPro-Regular", 4),
            GlyphBox("v0", "q", (21.5, 90.0, 26.0, 100.0), 98.0, 9.0, "MinionPro-It", 4, explicit_space_before=False),
        ]
        barriers = _identify_prose_barrier_ids(band, 9.0)
        self.assertEqual(barriers, {"u0", "u1", "u2"})
        self.assertNotIn("v0", barriers)


if __name__ == "__main__":
    unittest.main()
