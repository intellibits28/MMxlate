"""Stage 14 diagnostic regression checks against the two real Stage 13 false-accept PDF pages."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import pymupdf as fitz

from processors.math_extraction_poc.builder import extract_math_from_page
from processors.math_extraction_poc.models import DecisionOutcome
from tests.stage10_reliability.harness import rect_iou, rect_overlap_min
from tests.stage14_publisher_font_glyph.harness import STAGE13_HOLDOUT_DIR


class Stage13FailureDiagnosticsTests(unittest.TestCase):
    def _eval_stage13_item(self, item_id: str, pdf_path: str, page_number: int):
        gt = json.loads((STAGE13_HOLDOUT_DIR / "holdout_ground_truth.json").read_text(encoding="utf-8"))
        gt_map = {it["item_id"]: it for it in gt["items"]}
        gt_bb = tuple(float(v) for v in gt_map[item_id]["source_bbox"])
        with fitz.open(pdf_path) as doc:
            res = extract_math_from_page(doc[page_number - 1], page_number=page_number)
        matches = []
        for reg in res.regions:
            ov = rect_overlap_min(gt_bb, reg.bbox)
            iou = rect_iou(gt_bb, reg.bbox)
            if ov >= 0.15 or iou >= 0.08:
                matches.append((ov + iou, reg))
        matches.sort(key=lambda pair: pair[0], reverse=True)
        return matches[0][1] if matches else None

    def test_01_failure_a_real_pdf_no_longer_emits_truncated_zero_eq_two(self) -> None:
        pdf = "/sdcard/Download/s41586-025-10053-7.pdf"
        if not Path(pdf).exists():
            self.skipTest("Local Stage 13 diagnostic PDF missing")
        reg = self._eval_stage13_item("holdout13_nat10053_p03_02", pdf, 3)
        self.assertIsNotNone(reg)
        if reg.outcome == DecisionOutcome.ACCEPTED.value:
            self.assertEqual(reg.typst_output, "g_0 = 2")
            self.assertNotEqual(reg.typst_output, "0 = 2")

    def test_02_failure_b_real_pdf_no_longer_emits_asterisk(self) -> None:
        pdf = "/sdcard/Download/PNAS-2015-Block.pdf"
        if not Path(pdf).exists():
            self.skipTest("Local Stage 13 diagnostic PDF missing")
        reg = self._eval_stage13_item("holdout13_pnas_p09_01", pdf, 9)
        self.assertIsNotNone(reg)
        if reg.outcome == DecisionOutcome.ACCEPTED.value:
            self.assertEqual(reg.typst_output, "P < 0.05")
            self.assertNotIn("*", reg.typst_output or "")


if __name__ == "__main__":
    unittest.main()
