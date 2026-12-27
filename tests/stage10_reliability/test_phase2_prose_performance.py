"""Phase 2 tests: ordinary-font multi-signal prose filtering and quadratic complexity guards."""

from __future__ import annotations

import time
import unittest
from pathlib import Path

import pymupdf as fitz

from processors.math_extraction_poc import (
    DecisionOutcome,
    GlyphBox,
    MAX_DELIMITER_PAIRS,
    MAX_REGION_GLYPHS,
    PageGeometryMetadata,
    NormalizedPageGeometry,
    detect_math_regions,
    extract_math_from_page,
    extract_math_from_normalized_page,
)
from processors.math_extraction_poc.geometry import _is_prose_band


def _make_glyph(
    gid: str,
    text: str,
    x0: float,
    y0: float = 100.0,
    *,
    width: float = 5.5,
    height: float = 10.0,
    font_name: str = "TeXGyreTermesX-Regular",
    font_size: float = 10.0,
) -> GlyphBox:
    return GlyphBox(
        glyph_id=gid,
        text=text,
        bbox=(x0, y0, x0 + width, y0 + height),
        baseline_y=y0 + height - 2.0,
        font_size=font_size,
        font_name=font_name,
        page_number=1,
        source_text=text,
    )


def _line_glyphs(line: str, y0: float, font_name: str, prefix: str = "g") -> list[GlyphBox]:
    glyphs: list[GlyphBox] = []
    x = 50.0
    for idx, ch in enumerate(line):
        if ch == " ":
            x += 4.5
            continue
        glyphs.append(_make_glyph(f"{prefix}_{idx}", ch, x, y0=y0, font_name=font_name))
        x += 5.8
    return glyphs


class Phase2ProsePerformanceTests(unittest.TestCase):
    def test_is_math_font_distinguishes_text_vs_math_fonts(self) -> None:
        self.assertFalse(_make_glyph("g1", "a", 10, font_name="ABCDEF+TeXGyreTermesX-Regular").is_math_font)
        self.assertFalse(_make_glyph("g2", "a", 10, font_name="TeXGyrePagella-Bold").is_math_font)
        self.assertTrue(_make_glyph("g3", "a", 10, font_name="ABCDEF+TeXGyreTermesMath-Regular").is_math_font)
        self.assertFalse(_make_glyph("g4", "a", 10, font_name="LatinModernRoman10-Regular").is_math_font)
        self.assertTrue(_make_glyph("g5", "a", 10, font_name="LatinModernMath-Regular").is_math_font)
        self.assertFalse(_make_glyph("g6", "a", 10, font_name="STIXTwoText-Regular").is_math_font)
        self.assertTrue(_make_glyph("g7", "a", 10, font_name="STIXTwoMath-Regular").is_math_font)
        self.assertFalse(_make_glyph("g8", "a", 10, font_name="XYZWAB+CMR10").is_math_font)
        self.assertTrue(_make_glyph("g9", "\uf8ee", 10, font_name="HBIGSG+CMEX10").is_math_font)

    def test_multisignal_prose_band_filters_ordinary_and_roman_fonts(self) -> None:
        for fn in ("TeXGyreTermesX-Regular", "TimesNewRomanPSMT", "XCharter-Roman", "CMR10"):
            prose_band = _line_glyphs("In practice this means that version", y0=120.0, font_name=fn)
            self.assertTrue(_is_prose_band(prose_band, 10.0), f"Expected prose detection for {fn}")

        eq_band = _line_glyphs("y = sin(x) + cos(x)", y0=200.0, font_name="NewCMMath-Book")
        self.assertFalse(_is_prose_band(eq_band, 10.0))

    def test_complexity_guard_bounds_dense_delimiter_stress_case(self) -> None:
        # 240+ delimiter pairs across two rows on one column should hit explicit resource guard cleanly and quickly
        glyphs: list[GlyphBox] = []
        gid = 0
        for row_y in (100.0, 114.0):
            x = 20.0
            for _ in range(130):
                glyphs.append(_make_glyph(f"g{gid}", "(", x, y0=row_y, width=3.5, font_name="NewCMMath-Book"))
                gid += 1
                glyphs.append(_make_glyph(f"g{gid}", "x", x + 4.5, y0=row_y, width=4.0, font_name="NewCMMath-Book"))
                gid += 1
                glyphs.append(_make_glyph(f"g{gid}", ")", x + 9.0, y0=row_y, width=3.5, font_name="NewCMMath-Book"))
                gid += 1
                x += 14.0

        meta = PageGeometryMetadata(
            page_number=1,
            rotation=0,
            mediabox=(0.0, 0.0, 2000.0, 300.0),
            cropbox=(0.0, 0.0, 2000.0, 300.0),
            page_rect=(0.0, 0.0, 2000.0, 300.0),
            cropbox_offset=(0.0, 0.0),
            normalized_angle=0,
            body_font_size=10.0,
        )
        norm = NormalizedPageGeometry(metadata=meta, glyphs=tuple(glyphs), vector_lines=())
        t0 = time.perf_counter()
        res = extract_math_from_normalized_page(norm)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(elapsed_ms, 500.0)
        reasons = {d.uncertainty_reason for d in res.all_decisions if d.uncertainty_reason}
        self.assertTrue(
            "complexity_guard_exceeded_max_delimiter_pairs" in reasons
            or "complexity_guard_exceeded_max_region_glyphs" in reasons,
            f"Expected explicit complexity guard decision, got reasons={reasons}",
        )
        self.assertTrue(
            all(r.outcome != DecisionOutcome.ACCEPTED.value for r in res.regions),
            "Stress blob must not silently succeed",
        )

    def test_arxiv_2602_dense_pages_fast_and_zero_prose_explosions(self) -> None:
        pdf_path = Path("/sdcard/Download/2602.19141v1.pdf")
        if not pdf_path.exists():
            self.skipTest("arXiv 2602 PDF not present locally")
        with fitz.open(str(pdf_path)) as doc:
            for pno in (3, 5):
                t0 = time.perf_counter()
                res = extract_math_from_page(doc[pno - 1], page_number=pno)
                ms = (time.perf_counter() - t0) * 1000.0
                self.assertLess(ms, 2000.0, f"arXiv p.{pno} took {ms:.1f}ms (exceeded 2000ms budget)")
                for reg in res.regions:
                    if reg.outcome == DecisionOutcome.ACCEPTED.value and reg.typst_output:
                        self.assertNotIn("means", reg.typst_output.lower())
                        self.assertNotIn("practice", reg.typst_output.lower())


if __name__ == "__main__":
    unittest.main()
