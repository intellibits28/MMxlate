"""Stage 11 integrated verification suite: frozen hashes, 3-tier regression & holdout checks, and report integrity."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from processors.math_extraction_poc import DecisionOutcome
from tests.stage10_reliability.harness import (
    STAGE9_FROZEN_ARTIFACTS,
    STAGE9_REPORT_DIR,
    STAGE10_REPORT_DIR,
    collect_hashes,
    run_dataset_evaluation,
)
from tests.stage11_fidelity.harness import (
    PROTECTED_PRODUCTION_FILES,
    STAGE10_FROZEN_ARTIFACTS,
    STAGE11_HOLDOUT_DIR,
    STAGE11_REPORT_DIR,
)


class Stage11IntegratedTests(unittest.TestCase):
    def test_01_all_protected_baseline_hashes_match_phase0(self) -> None:
        phase0 = json.loads((STAGE11_REPORT_DIR / "phase0_baseline.json").read_text(encoding="utf-8"))
        self.assertEqual(collect_hashes(STAGE9_FROZEN_ARTIFACTS), phase0["stage9_artifact_sha256"])
        self.assertEqual(collect_hashes(STAGE10_FROZEN_ARTIFACTS), phase0["stage10_artifact_sha256"])
        self.assertEqual(collect_hashes(PROTECTED_PRODUCTION_FILES), phase0["protected_files_sha256"])
        db_paths = tuple(sorted(Path("workspace/progress").glob("*.db")))
        self.assertEqual(collect_hashes(db_paths), phase0["progress_db_sha256"])

    def test_02_stage9_regression_and_holdouts_zero_corrupt_accepts(self) -> None:
        if not Path("/sdcard/Download/2602.19141v1.pdf").exists():
            self.skipTest("Local PDFs unavailable")

        s9 = run_dataset_evaluation(
            STAGE9_REPORT_DIR / "dataset_manifest.json",
            STAGE9_REPORT_DIR / "ground_truth.json",
            render_accepted=False,
        )
        for it in s9["items"]:
            self.assertFalse(it["corrupted_typst_detected"], f"{it['item_id']}: {it['corrupted_reasons']}")
            if it["item_id"] == "gt_gdocs_p14_01":
                self.assertEqual(it["primary_outcome"], DecisionOutcome.ACCEPTED.value)
                self.assertEqual(it["primary_typst"], "sigma(z) = 1 / (1 + e^(-z))")
            else:
                self.assertNotEqual(it["primary_outcome"], DecisionOutcome.ACCEPTED.value)
            if it["item_id"] == "gt_springer_p06_03":
                self.assertEqual(it["primary_outcome"], DecisionOutcome.UNSUPPORTED_STRUCTURE.value)
                self.assertEqual(it["primary_uncertainty_reason"], "unsupported_publisher_symbol_font_glyph")

        s10 = run_dataset_evaluation(
            STAGE10_REPORT_DIR / "holdout" / "holdout_manifest.json",
            STAGE10_REPORT_DIR / "holdout" / "holdout_ground_truth.json",
            render_accepted=False,
        )
        s10_map = {it["item_id"]: it for it in s10["items"]}
        for it in s10["items"]:
            self.assertFalse(it["corrupted_typst_detected"])
        self.assertEqual(s10_map["holdout_sensors_p08_01"]["primary_outcome"], DecisionOutcome.ACCEPTED.value)
        self.assertEqual(s10_map["holdout_sensors_p08_01"]["primary_typst"], "N(mu, sigma)")
        self.assertEqual(s10_map["holdout_sensors_p11_02"]["primary_outcome"], DecisionOutcome.ACCEPTED.value)
        self.assertEqual(s10_map["holdout_sensors_p11_02"]["primary_typst"], "tau = 0")
        self.assertEqual(s10_map["holdout_arxiv_p05_01"]["matched_region_count"], 0)

        s11 = run_dataset_evaluation(
            STAGE11_HOLDOUT_DIR / "holdout_manifest.json",
            STAGE11_HOLDOUT_DIR / "holdout_ground_truth.json",
            render_accepted=False,
        )
        s11_map = {it["item_id"]: it for it in s11["items"]}
        for it in s11["items"]:
            self.assertFalse(it["corrupted_typst_detected"])
        self.assertEqual(s11_map["holdout11_calc_p22_01"]["primary_outcome"], DecisionOutcome.ACCEPTED.value)
        self.assertEqual(s11_map["holdout11_calc_p22_01"]["primary_typst"], "X union Y")
        self.assertEqual(s11_map["holdout11_calc_p22_03"]["matched_region_count"], 0)

    def test_03_all_stage11_deliverables_and_invariants_present(self) -> None:
        required_files = (
            "phase0_baseline.json",
            "phase1_mixed_font_math.json",
            "phase2_prose_labels.json",
            "phase3_font_registry.json",
            "phase4_structure_coverage.json",
            "phase5_ocr_feasibility.json",
            "font_capability_registry.json",
            "baseline_comparison.json",
            "evaluation_summary.json",
            "per_document_results.json",
            "failure_catalog.json",
            "performance_report.json",
            "visual_review/index.json",
            "architecture_review.md",
            "stage11_final_report.md",
        )
        for rel in required_files:
            p = STAGE11_REPORT_DIR / rel
            self.assertTrue(p.exists(), f"Missing Stage 11 deliverable: {p}")
            self.assertGreater(p.stat().st_size, 0, f"Empty deliverable: {p}")

        ev_sum = json.loads((STAGE11_REPORT_DIR / "evaluation_summary.json").read_text(encoding="utf-8"))
        self.assertTrue(ev_sum["combined_score_omitted"])
        self.assertTrue(ev_sum["metrics_kept_separate_from_ocr"])
        self.assertFalse(ev_sum["G_scanned_pdf_and_ocr_feasibility"]["real_world_scanned_math_verified"])

        vis = json.loads((STAGE11_REPORT_DIR / "visual_review" / "index.json").read_text(encoding="utf-8"))
        for tier_summary in vis["real_world_tier_summaries"].values():
            self.assertEqual(tier_summary["unverified"], 0)
            self.assertEqual(tier_summary["visually_inspected"], tier_summary["total_accepted"])
        for entry in vis["real_world_accepted_entries"]:
            self.assertTrue(entry["visual_inspection_performed"])
            self.assertIn(entry["visual_verdict"], ("exact_match", "partial_match", "incorrect"))


if __name__ == "__main__":
    unittest.main()
