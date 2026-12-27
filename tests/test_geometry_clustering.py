"""Stage 5 geometry clustering regression tests for `processors/mathematics.py`."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any

import pymupdf as fitz

from exporters.pdf_exporter import TypstPDFExporter
from parsers.pdf import PDFParser
from processors.mathematics import merge_fragmented_equation_items
from qa.completeness import check_completeness
from qa.structure import check_structure
from tests.test_synthetic_math_regression import (
    _compile_typst_source_pdf,
    _populate_mock_burmese_translations,
)


_HAS_TYPST = shutil.which("typst") is not None


def _mk_item(
    text: str,
    bbox: list[float],
    *,
    font_size: float = 11.0,
    font: str = "CMMI10",
) -> dict[str, Any]:
    """Create a synthetic raw text item shaped identically to `PDFParser` output."""
    return {
        "kind": "text",
        "bbox": list(bbox),
        "text": text,
        "avg_font_size": font_size,
        "is_bold": False,
        "is_italic": False,
        "is_mono": False,
        "is_top_margin": False,
        "is_bottom_margin": False,
        "is_margin": False,
        "raw_block": {
            "type": 0,
            "bbox": list(bbox),
            "lines": [
                {
                    "bbox": list(bbox),
                    "spans": [
                        {
                            "text": text,
                            "font": font,
                            "size": font_size,
                            "bbox": list(bbox),
                        }
                    ],
                }
            ],
        },
    }


def _equation_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        it
        for it in items
        if it.get("math_analysis") is not None and it["math_analysis"].is_equation_block
    ]


class TestGeometryClusteringRefinements(unittest.TestCase):
    """Targeted regression coverage for equation clustering false merges & false splits."""

    def test_independent_equations_small_vertical_separation(self) -> None:
        # 1a. Distinct equation numbers (1) and (2) separated by 12pt vertical gap -> expected 2
        numbered = [
            _mk_item("a = x + 1   (1)", [180, 200, 320, 214]),
            _mk_item("b = y + 2   (2)", [180, 226, 320, 240]),
        ]
        out_num = _equation_items(
            merge_fragmented_equation_items(numbered, page_width=595.0, body_font_size=11.0)
        )
        self.assertEqual(len(out_num), 2)

        # 1b. Two complete unnumbered equations separated by 14pt (> tight aligned threshold) -> expected 2
        unnumbered = [
            _mk_item("a = x^2 + 1", [180, 200, 280, 214]),
            _mk_item("b = y^2 + 2", [180, 228, 280, 242]),
        ]
        out_unnum = _equation_items(
            merge_fragmented_equation_items(unnumbered, page_width=595.0, body_font_size=11.0)
        )
        self.assertEqual(len(out_unnum), 2)

    def test_multiline_aligned_and_continuation_equations_stay_grouped(self) -> None:
        # 2a. Leading continuation operator `=` -> expected 1
        cont_lead = [
            _mk_item("f(x) = a x + b", [180, 200, 300, 214]),
            _mk_item("= c x + d   (1)", [205, 220, 320, 234]),
        ]
        out_lead = _equation_items(
            merge_fragmented_equation_items(cont_lead, page_width=595.0, body_font_size=11.0)
        )
        self.assertEqual(len(out_lead), 1)

        # 2b. Tightly aligned 2-line system (6pt gap) sharing equation number (1) -> expected 1
        aligned_sys = [
            _mk_item("f(x) = a x + b", [180, 200, 300, 214]),
            _mk_item("g(x) = c x + d   (1)", [180, 220, 320, 234]),
        ]
        out_sys = _equation_items(
            merge_fragmented_equation_items(aligned_sys, page_width=595.0, body_font_size=11.0)
        )
        self.assertEqual(len(out_sys), 1)

        # 2c. Trailing `+` operator continuation across wider 18pt vertical gap -> expected 1
        cont_trail = [
            _mk_item("f(x) = a / b +", [180, 200, 300, 214]),
            _mk_item("c / d   (1)", [205, 232, 300, 246]),
        ]
        out_trail = _equation_items(
            merge_fragmented_equation_items(cont_trail, page_width=595.0, body_font_size=11.0)
        )
        self.assertEqual(len(out_trail), 1)

    def test_equations_separated_by_burmese_or_english_prose(self) -> None:
        # 3a. Burmese prose between equations (previously missed by ASCII-only word count) -> expected 2
        burmese_sep = [
            _mk_item("y = x + 1", [180, 200, 260, 214]),
            _mk_item("ဤညီမျှခြင်းမှ အောက်ပါအတိုင်း ရရှိပါသည်။", [72, 216, 450, 228], font="Pyidaungsu"),
            _mk_item("z = y + 2", [180, 230, 260, 244]),
        ]
        out_my = _equation_items(
            merge_fragmented_equation_items(burmese_sep, page_width=595.0, body_font_size=11.0)
        )
        self.assertEqual(len(out_my), 2)

        # 3b. English prose sentence between equations -> expected 2
        en_sep = [
            _mk_item("y = x + 1", [180, 200, 260, 214]),
            _mk_item("where the following relation holds:", [72, 216, 350, 228], font="Times-Roman"),
            _mk_item("z = y + 2", [180, 230, 260, 244]),
        ]
        out_en = _equation_items(
            merge_fragmented_equation_items(en_sep, page_width=595.0, body_font_size=11.0)
        )
        self.assertEqual(len(out_en), 2)

        # 3c. Short 1-word English prose connector ("where") in same/single column -> expected 2
        short_en_sep = [
            _mk_item("y = x + 1", [180, 200, 260, 214]),
            _mk_item("where", [72, 216, 115, 228], font="Times-Roman"),
            _mk_item("z = y + 2", [180, 230, 260, 244]),
        ]
        out_short = _equation_items(
            merge_fragmented_equation_items(
                short_en_sep, page_width=595.0, body_font_size=11.0, is_two_col=True, gutter_x=500.0
            )
        )
        self.assertEqual(len(out_short), 2)

    def test_equations_with_different_font_sizes_stay_separate_while_subscripts_merge(self) -> None:
        # 4a. Distinct substantial font sizes (18pt vs 9.5pt) -> expected 2
        diff_fs = [
            _mk_item("E = m c^2", [180, 200, 300, 220], font_size=18.0),
            _mk_item("p = m v", [180, 230, 260, 241], font_size=9.5),
        ]
        out_diff = _equation_items(
            merge_fragmented_equation_items(diff_fs, page_width=595.0, body_font_size=11.0)
        )
        self.assertEqual(len(out_diff), 2)

        # 4b. Tiny subscript limit fragment ("i=1", 7.0pt) still absorbed into 11pt summation eq -> expected 1
        with_limit = [
            _mk_item("S = sum x_i", [180, 200, 280, 214], font_size=11.0),
            _mk_item("i=1", [205, 216, 225, 224], font_size=7.0),
        ]
        out_lim = _equation_items(
            merge_fragmented_equation_items(with_limit, page_width=595.0, body_font_size=11.0)
        )
        self.assertEqual(len(out_lim), 1)

    def test_aligned_baselines_independent_structures_and_gutter_isolation(self) -> None:
        # 5a. Side-by-side independent equations on same baseline (30pt horizontal gap) -> expected 2
        side_by_side = [
            _mk_item("x = a + 1", [120, 200, 200, 214]),
            _mk_item("y = b + 2", [230, 200, 310, 214]),
        ]
        out_sbs = _equation_items(
            merge_fragmented_equation_items(side_by_side, page_width=595.0, body_font_size=11.0)
        )
        self.assertEqual(len(out_sbs), 2)

        # 5b. Two-column equations separated by gutter_x=297.5 (25pt apart across gutter) -> expected 2
        across_gutter = [
            _mk_item("x = 1", [230, 200, 285, 214]),
            _mk_item("y = 2", [310, 200, 365, 214]),
        ]
        out_gut = _equation_items(
            merge_fragmented_equation_items(
                across_gutter, page_width=595.0, body_font_size=11.0, is_two_col=True, gutter_x=297.5
            )
        )
        self.assertEqual(len(out_gut), 2)

    def test_overlapping_bounding_boxes_and_reading_order(self) -> None:
        # 6a. Overlapping 2D fraction denominator & rhs -> expected 1
        ov_2d = [
            _mk_item("df", [200, 198, 220, 210]),
            _mk_item("dx = 2 x", [198, 208, 265, 220]),
        ]
        out_2d = _equation_items(
            merge_fragmented_equation_items(ov_2d, page_width=595.0, body_font_size=11.0)
        )
        self.assertEqual(len(out_2d), 1)

        # 6b. Slightly vertically jittered overlapping same-line fragments preserve left-to-right order
        ov_same_line = [
            _mk_item("y =", [180, 202, 204, 216]),
            _mk_item("a + b", [202, 200, 250, 215]),
        ]
        out_sl = _equation_items(
            merge_fragmented_equation_items(ov_same_line, page_width=595.0, body_font_size=11.0)
        )
        self.assertEqual(len(out_sl), 1)
        self.assertEqual(out_sl[0]["text"], "y = a + b")

    @unittest.skipUnless(_HAS_TYPST, "Typst CLI is required for end-to-end boundary/rotated PDF checks")
    def test_page_boundaries_and_rotated_equation_regions_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)

            # 7. Equations near top/bottom page boundaries on digital PDF -> expected 2
            typ_bounds = """#set page(width: 595pt, height: 842pt, margin: (x: 60pt, y: 18pt))
#set text(size: 11pt)
$ y_1 = x + 1 quad (1) $
#v(680pt)
$ y_2 = w + 2 quad (2) $
"""
            bounds_pdf = td_p / "bounds.pdf"
            _compile_typst_source_pdf(typ_bounds, bounds_pdf)
            ir_bounds = PDFParser().extract(str(bounds_pdf), td_p / "ext_bounds")
            eqs_b = [b for b in ir_bounds.blocks if b.block_type == "equation"]
            self.assertEqual(len(eqs_b), 2)
            _populate_mock_burmese_translations(ir_bounds)
            out_b = td_p / "bounds_mm.pdf"
            TypstPDFExporter().export_pdf(ir_bounds, out_b, td_p / "ws_b", notes_mode="none")
            self.assertEqual(check_completeness(ir_bounds).errors, [])
            self.assertNotEqual(check_structure(ir_bounds, output_pdf_path=out_b)["status"], "failed")

            # 8. Rotated 90 & 270 pages each with two closely spaced numbered equations -> expected 4 total (2 per page)
            rot_pdf = td_p / "rot_multi.pdf"
            doc = fitz.open()
            for p_idx, rot in enumerate((90, 270), start=1):
                pg = doc.new_page(width=595, height=842)
                pg.insert_text(
                    (72, 120),
                    f"Page {p_idx} introduces two distinct numbered equations closely spaced.",
                    fontsize=11,
                )
                pg.insert_text((180, 200), f"a_{p_idx} = x + 1   ({p_idx}a)", fontsize=12)
                pg.insert_text((180, 224), f"b_{p_idx} = y + 2   ({p_idx}b)", fontsize=12)
                pg.set_rotation(rot)
            doc.save(str(rot_pdf))
            doc.close()

            ir_rot = PDFParser().extract(str(rot_pdf), td_p / "ext_rot")
            eqs_r = [b for b in ir_rot.blocks if b.block_type == "equation"]
            self.assertEqual(len(eqs_r), 4)
            self.assertEqual([b.source_page for b in eqs_r], [1, 1, 2, 2])
            _populate_mock_burmese_translations(ir_rot)
            out_r = td_p / "rot_mm.pdf"
            TypstPDFExporter().export_pdf(ir_rot, out_r, td_p / "ws_r", notes_mode="none")
            self.assertEqual(check_completeness(ir_rot).errors, [])
            self.assertNotEqual(check_structure(ir_rot, output_pdf_path=out_r)["status"], "failed")


if __name__ == "__main__":
    unittest.main()
