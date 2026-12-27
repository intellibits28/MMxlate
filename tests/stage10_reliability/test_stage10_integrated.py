"""Stage 10 integrated verification tests: frozen hashes, regression invariants, and holdout gates."""

from __future__ import annotations

import json
import time
import unittest
from pathlib import Path

import pymupdf as fitz

from processors.math_extraction_poc import DecisionOutcome, extract_math_from_page
from tests.stage10_reliability.harness import (
    STAGE9_FROZEN_ARTIFACTS,
    STAGE9_REPORT_DIR,
    STAGE10_REPORT_DIR,
    collect_hashes,
    run_dataset_evaluation,
)


class Stage10IntegratedTests(unittest.TestCase):
    def test_frozen_stage9_artifacts_unchanged_from_phase0(self) -> None:
        phase0 = json.loads((STAGE10_REPORT_DIR / "phase0_baseline.json").read_text(encoding="utf-8"))
        recorded = phase0["stage9_artifact_sha256"]
        current = collect_hashes(STAGE9_FROZEN_ARTIFACTS)
        self.assertEqual(current, recorded)

    def test_stage10_reports_exist_and_consistent(self) -> None:
        required_files = (
            "phase0_baseline.json",
            "phase1_strict_gate.json",
            "phase2_prose_performance.json",
            "phase3_unicode_scripts.json",
            "phase4_cmex_delimiters.json",
            "stage9_regression_comparison.json",
            "holdout_evaluation.json",
            "visual_review_index.json",
            "remediation_summary.md",
        )
        for fname in required_files:
            p = STAGE10_REPORT_DIR / fname
            self.assertTrue(p.exists(), f"Missing Stage 10 report: {p}")
            self.assertGreater(p.stat().st_size, 0)

        comp = json.loads((STAGE10_REPORT_DIR / "stage9_regression_comparison.json").read_text(encoding="utf-8"))
        self.assertEqual(comp["totals_before_vs_after"]["false_accepted_before"], 14)
        self.assertEqual(comp["totals_before_vs_after"]["false_accepted_after"], 0)
        self.assertEqual(comp["totals_before_vs_after"]["exact_semantic_match_after"], 1)

    def test_integrated_stage9_and_holdout_zero_corrupt_accepts_and_bounded_latency(self) -> None:
        arxiv_pdf = Path("/sdcard/Download/2602.19141v1.pdf")
        if not arxiv_pdf.exists():
            self.skipTest("Stage 9 PDFs not present locally")

        # Verify arXiv p.3 and p.5 live runtime bound (< 2000ms without tracemalloc overhead)
        with fitz.open(str(arxiv_pdf)) as doc:
            for pno in (3, 5):
                t0 = time.perf_counter()
                res = extract_math_from_page(doc[pno - 1], page_number=pno)
                ms = (time.perf_counter() - t0) * 1000.0
                self.assertLess(ms, 2000.0, f"arXiv p.{pno} exceeded 2000ms: {ms:.1f}ms")
                self.assertGreater(len(res.regions), 0)

        # Verify frozen Stage 9 dataset: 0 corrupted accepts and clean sigmoid reconstruction
        s9_res = run_dataset_evaluation(
            STAGE9_REPORT_DIR / "dataset_manifest.json",
            STAGE9_REPORT_DIR / "ground_truth.json",
            render_accepted=False,
        )
        for it in s9_res["items"]:
            self.assertFalse(
                it["corrupted_typst_detected"],
                f"Corrupted Typst on {it['item_id']}: {it['corrupted_reasons']}",
            )
            if it["item_id"] == "gt_gdocs_p14_01":
                self.assertEqual(it["primary_outcome"], DecisionOutcome.ACCEPTED.value)
                self.assertEqual(it["primary_typst"], "sigma(z) = 1 / (1 + e^(-z))")
            else:
                self.assertNotEqual(it["primary_outcome"], DecisionOutcome.ACCEPTED.value)

        # Verify unseen holdout dataset: 0 corrupted accepts and 0 regions on prose control
        hdir = STAGE10_REPORT_DIR / "holdout"
        hold_res = run_dataset_evaluation(
            hdir / "holdout_manifest.json",
            hdir / "holdout_ground_truth.json",
            render_accepted=False,
        )
        for it in hold_res["items"]:
            self.assertFalse(
                it["corrupted_typst_detected"],
                f"Corrupted Typst on holdout {it['item_id']}: {it['corrupted_reasons']}",
            )
            if it["item_id"] == "holdout_arxiv_p05_01":
                self.assertEqual(it["matched_region_count"], 0)


if __name__ == "__main__":
    unittest.main()
