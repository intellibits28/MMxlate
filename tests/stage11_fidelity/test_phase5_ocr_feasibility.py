"""Phase 5 tests: scanned PDF and Termux OCR feasibility audit & uncertainty preservation."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from processors.ocr import is_tesseract_available
from tests.stage11_fidelity.harness import STAGE11_REPORT_DIR


class Phase5OCRFeasibilityTests(unittest.TestCase):
    def test_01_ocr_report_separates_metrics_and_marks_scanned_math_unverified(self) -> None:
        report_p = STAGE11_REPORT_DIR / "phase5_ocr_feasibility.json"
        self.assertTrue(report_p.exists())
        data = json.loads(report_p.read_text(encoding="utf-8"))
        self.assertFalse(data["real_world_scanned_math_verified"])
        self.assertTrue(data["metrics_kept_separate_from_digital_pdf"])
        self.assertGreaterEqual(len(data["probes"]), 3)
        for probe in data["probes"]:
            if probe.get("available", True):
                self.assertIn("ocr_ms", probe)
                self.assertIn("source_sha256", probe)
                self.assertIn("mean_word_conf", probe)

    def test_02_tesseract_availability_and_no_unverified_math_claims(self) -> None:
        info = is_tesseract_available()
        self.assertIn("available", info)
        if info["available"]:
            self.assertIn("eng", info["languages"])

        report_p = STAGE11_REPORT_DIR / "phase5_ocr_feasibility.json"
        data = json.loads(report_p.read_text(encoding="utf-8"))
        # Verify digital-to-raster probes documented low confidence / garbling rather than clean formula parse
        math_probes = [p for p in data["probes"] if p.get("category") == "synthetic_digital_to_raster_math_probe"]
        self.assertEqual(len(math_probes), 2)
        for mp in math_probes:
            self.assertLess(mp["mean_word_conf"], 60.0)


if __name__ == "__main__":
    unittest.main()
