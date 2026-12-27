"""Stage 13 integrated verification suite: frozen hashes, all 10 deliverables, visual review, and holdout safety."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from processors.math_extraction_poc import DecisionOutcome
from tests.stage10_reliability.harness import run_dataset_evaluation, sha256_file
from tests.stage12_geometry_isolation.harness import STAGE12_HOLDOUT_DIR
from tests.stage13_semantic_boundary.harness import STAGE13_HOLDOUT_DIR, STAGE13_REPORT_DIR


class Stage13IntegratedTests(unittest.TestCase):
    def test_01_all_protected_and_frozen_hashes_intact(self) -> None:
        manifest = json.loads((STAGE13_REPORT_DIR / "integrity_manifest.json").read_text(encoding="utf-8"))
        hash_sections = (
            "protected_production_files_sha256",
            "progress_db_sha256",
            "stage4_artifacts_sha256",
            "stage9_artifacts_sha256",
            "stage10_artifacts_sha256",
            "stage11_artifacts_sha256",
            "stage12_artifacts_sha256",
            "stage13_holdout_frozen_sha256",
            "stage13_poc_frozen_sha256",
        )
        for section in hash_sections:
            entries = manifest.get(section, {})
            self.assertGreater(len(entries), 0, f"Missing hash section: {section}")
            for rel_path, expected_sha in entries.items():
                p = Path(rel_path)
                self.assertTrue(p.exists(), f"Missing file in {section}: {rel_path}")
                self.assertEqual(sha256_file(p), expected_sha, f"Hash mismatch in {section}: {rel_path}")

    def test_02_all_ten_deliverables_and_visual_index_valid(self) -> None:
        required_md = (
            "stage13_final_report.md",
            "root_cause_analysis.md",
            "architecture_review.md",
            "evaluation_summary.md",
            "per_document_results.md",
            "failure_catalog.md",
            "semantic_boundary_diagnostics.md",
            "performance_report.md",
            "integrity_manifest.md",
            "visual_review.md",
        )
        required_json = (
            "evaluation_summary.json",
            "per_document_results.json",
            "failure_catalog.json",
            "performance_report.json",
            "integrity_manifest.json",
            "semantic_boundary_diagnostics_pre_fix.json",
            "visual_review/index.json",
        )
        for rel in required_md + required_json:
            p = STAGE13_REPORT_DIR / rel
            self.assertTrue(p.exists(), f"Missing deliverable: {p}")
            text = p.read_text(encoding="utf-8")
            self.assertGreater(len(text.strip()), 30, f"Empty deliverable: {p}")
            if rel.endswith(".json"):
                json.loads(text)

        vis_idx = json.loads((STAGE13_REPORT_DIR / "visual_review" / "index.json").read_text(encoding="utf-8"))
        entries = vis_idx["entries"]
        self.assertEqual(len(entries), 19)
        for e in entries:
            self.assertTrue(e["visual_inspection_performed"], e["item_id"])
            self.assertIn(e["visual_verdict"], ("visually_exact", "visually_incorrect"))
            self.assertTrue(Path(e["rendered_output_png"]).exists(), e["rendered_output_png"])
            if e["tier"] in ("stage9_regression", "stage10_regression", "stage11_regression", "stage12_regression"):
                self.assertEqual(e["visual_verdict"], "visually_exact", e["item_id"])

        ev_sum = json.loads((STAGE13_REPORT_DIR / "evaluation_summary.json").read_text(encoding="utf-8"))
        self.assertTrue(ev_sum["combined_score_omitted"])
        self.assertTrue(ev_sum["raw_and_traced_timings_separated"])
        self.assertTrue(ev_sum["not_production_ready"])

    def test_03_stage12_holdout_fixed_and_stage13_holdout_zero_corrupt(self) -> None:
        if not Path("/sdcard/Download/2511.14590v1.pdf").exists():
            self.skipTest("Local holdout PDFs unavailable")

        s12 = run_dataset_evaluation(
            STAGE12_HOLDOUT_DIR / "holdout_manifest.json",
            STAGE12_HOLDOUT_DIR / "holdout_ground_truth.json",
            render_accepted=False,
        )
        s12_map = {it["item_id"]: it for it in s12["items"]}
        for it in s12["items"]:
            self.assertFalse(it["corrupted_typst_detected"])
        self.assertEqual(s12_map["holdout12_2511_p25_01"]["primary_outcome"], DecisionOutcome.ACCEPTED.value)
        self.assertEqual(s12_map["holdout12_2511_p25_01"]["primary_typst"], "abs(z) < 15")

        s13 = run_dataset_evaluation(
            STAGE13_HOLDOUT_DIR / "holdout_manifest.json",
            STAGE13_HOLDOUT_DIR / "holdout_ground_truth.json",
            render_accepted=False,
        )
        s13_map = {it["item_id"]: it for it in s13["items"]}
        for it in s13["items"]:
            self.assertFalse(it["corrupted_typst_detected"])
        self.assertEqual(s13_map["holdout13_nat09920_p03_01"]["primary_typst"], "abs(y) < 1")
        self.assertNotEqual(s13_map["holdout13_nat10053_p03_01"]["primary_outcome"], DecisionOutcome.ACCEPTED.value)
        self.assertNotEqual(s13_map["holdout13_nat10053_p03_03"]["primary_outcome"], DecisionOutcome.ACCEPTED.value)
        self.assertEqual(s13_map["holdout13_nat09920_p03_02"]["matched_region_count"], 0)
        self.assertEqual(s13_map["holdout13_ch12_p09_04"]["matched_region_count"], 0)
        self.assertEqual(s13_map["holdout13_nat10053_p03_04"]["matched_region_count"], 0)


if __name__ == "__main__":
    unittest.main()
