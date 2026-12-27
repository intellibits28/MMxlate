"""Stage 14 tests for raw PDF explicit whitespace evidence and backward compatibility."""

from __future__ import annotations

import unittest

import pymupdf as fitz

from processors.math_extraction_poc.geometry import (
    _identify_prose_barrier_ids,
    extract_raw_page_geometry,
    normalize_page_geometry,
)
from processors.math_extraction_poc.models import GlyphBox


class WhitespaceEvidenceTests(unittest.TestCase):
    def test_01_raw_and_normalized_glyphs_preserve_explicit_space_before(self) -> None:
        doc = fitz.open()
        page = doc.new_page(width=400, height=200)
        page.insert_text((40, 80), "value g", fontsize=10, fontname="helv")
        raw_glyphs, raw_lines, info = extract_raw_page_geometry(page, page_number=1)
        doc.close()

        texts = [g.text for g in raw_glyphs]
        self.assertEqual("".join(texts), "valueg")
        flags = [g.explicit_space_before for g in raw_glyphs]
        self.assertEqual(flags, [False, False, False, False, False, True])

        norm = normalize_page_geometry(
            raw_glyphs,
            raw_lines,
            page_number=1,
            rotation=info["rotation"],
            mediabox=info["mediabox"],
            cropbox=info["cropbox"],
            page_rect=info["page_rect"],
        )
        self.assertEqual([g.explicit_space_before for g in norm.glyphs], flags)

    def test_02_narrow_kerning_without_explicit_space_still_groups_prose_word(self) -> None:
        # Synthetic prose letters at 1.0pt gap with explicit_space_before=False still merge into one barrier word.
        band = [
            GlyphBox("g0", "w", (10.0, 90.0, 15.0, 100.0), 98.0, 10.0, "CMR10"),
            GlyphBox("g1", "o", (16.0, 90.0, 20.0, 100.0), 98.0, 10.0, "CMR10"),
            GlyphBox("g2", "r", (21.0, 90.0, 24.0, 100.0), 98.0, 10.0, "CMR10"),
            GlyphBox("g3", "d", (25.0, 90.0, 29.0, 100.0), 98.0, 10.0, "CMR10"),
        ]
        barriers = _identify_prose_barrier_ids(band, 10.0)
        self.assertEqual(barriers, {"g0", "g1", "g2", "g3"})

    def test_03_explicit_space_breaks_tight_gap_before_single_variable(self) -> None:
        # 1.0pt gap (<= 1.4pt word_gap) with explicit_space_before=True splits 'value' from 'g'.
        band = [
            GlyphBox("g0", "v", (10.0, 90.0, 14.0, 100.0), 98.0, 8.2, "HardingText-Regular"),
            GlyphBox("g1", "a", (14.0, 90.0, 18.0, 100.0), 98.0, 8.2, "HardingText-Regular"),
            GlyphBox("g2", "l", (18.0, 90.0, 20.0, 100.0), 98.0, 8.2, "HardingText-Regular"),
            GlyphBox("g3", "u", (20.0, 90.0, 24.0, 100.0), 98.0, 8.2, "HardingText-Regular"),
            GlyphBox("g4", "e", (24.0, 90.0, 28.0, 100.0), 98.0, 8.2, "HardingText-Regular"),
            GlyphBox("g5", "g", (29.0, 90.0, 33.0, 100.0), 98.0, 8.2, "HardingText-Regular", explicit_space_before=True),
        ]
        barriers = _identify_prose_barrier_ids(band, 8.2)
        self.assertEqual(barriers, {"g0", "g1", "g2", "g3", "g4"})
        self.assertNotIn("g5", barriers)


if __name__ == "__main__":
    unittest.main()
