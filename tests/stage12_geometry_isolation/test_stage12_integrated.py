"""Stage 12 integrated verification suite: frozen hashes, deliverables, visual review, and regression checks."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from processors.math_extraction_poc import DecisionOutcome
from tests.stage10_reliability.harness import run_dataset_evaluation, sha256_file
from tests.stage12_geometry_isolation.harness import STAGE12_HOLDOUT_DIR, STAGE12_REPORT_DIR


class Stage12IntegratedTests(unittest.TestCase):
    def test_01_all_frozen_and_protected_hashes_intact(self) -> None:
        manifest = json.loads((STAGE12_REPORT_DIR / "integrity_manifest.json").read_text(encoding="utf-8"))
        hash_sections = (
            "protected_production_files_sha256",
            "progress_db_sha256",
            "stage4_artifacts_sha256",
            "stage9_artifacts_sha256",
            "stage10_artifacts_sha256",
            "stage11_artifacts_sha256",
            "stage12_holdout_frozen_sha256",
        )
        poc_entries = manifest.get("stage12_poc_frozen_sha256", {})
        self.assertGreater(len(poc_entries), 0, "Missing stage12_poc_frozen_sha256 baseline record")
        for section in hash_sections:
            entries = manifest.get(section, {})
            self.assertGreater(len(entries), 0, f"Missing or empty hash section: {section}")
            for rel_path, expected_sha in entries.items():
                p = Path(rel_path)
                self.assertTrue(p.exists(), f"Missing frozen/protected file in {section}: {rel_path}")
                self.assertEqual(sha256_file(p), expected_sha, f"Hash mismatch in {section}: {rel_path}")

    def test_02_all_ten_deliverables_and_visual_index_valid(self) -> None:
        required_deliverables = (
            "stage12_final_report.md",
            "architecture_review.md",
            "root_cause_analysis.md",
            "evaluation_summary.json",
            "per_document_results.json",
            "geometry_diagnostics.json",
            "failure_catalog.json",
            "performance_report.json",
            "integrity_manifest.json",
            "visual_review.md",
            "visual_review/index.json",
        )
        for rel in required_deliverables:
            p = STAGE12_REPORT_DIR / rel
            self.assertTrue(p.exists(), f"Missing deliverable: {p}")
            text = p.read_text(encoding="utf-8")
            self.assertGreater(len(text.strip()), 20, f"Empty deliverable: {p}")
            if rel.endswith(".json"):
                json.loads(text)

        vis_index = json.loads((STAGE12_REPORT_DIR / "visual_review" / "index.json").read_text(encoding="utf-8"))
        entries = vis_index["entries"]
        self.assertEqual(len(entries), 15)
        for entry in entries:
            self.assertTrue(entry["visual_inspection_performed"], entry["item_id"])
            self.assertIn(entry["visual_verdict"], ("visually_exact", "visually_incorrect"))
            self.assertTrue(Path(entry["rendered_output_png"]).exists(), entry["rendered_output_png"])
            if entry["tier"] == "stage11_regression":
                self.assertEqual(entry["visual_verdict"], "visually_exact", entry["item_id"])

        eval_sum = json.loads((STAGE12_REPORT_DIR / "evaluation_summary.json").read_text(encoding="utf-8"))
        self.assertTrue(eval_sum["combined_score_omitted"])
        self.assertTrue(eval_sum["raw_and_traced_timings_separated"])
        self.assertTrue(eval_sum["not_production_ready"])
        self.assertEqual(eval_sum["stage11_vs_stage12_comparison"]["stage12_p196_false_accepts_after"], 0)

        diag = json.loads((STAGE12_REPORT_DIR / "geometry_diagnostics.json").read_text(encoding="utf-8"))
        self.assertIn("failure_a_holdout11_p196_p04_01", diag)
        self.assertIn("stage12_post_fix_comparison", diag)

    def test_03_stage12_holdout_zero_corrupt_accepts(self) -> None:
        if not Path("/sdcard/Download/2511.14590v1.pdf").exists():
            self.skipTest("Local Stage 12 holdout PDFs unavailable")

        s12 = run_dataset_evaluation(
            STAGE12_HOLDOUT_DIR / "holdout_manifest.json",
            STAGE12_HOLDOUT_DIR / "holdout_ground_truth.json",
            render_accepted=False,
        )
        s12_map = {it["item_id"]: it for it in s12["items"]}
        for it in s12["items"]:
            self.assertFalse(it["corrupted_typst_detected"], f"{it['item_id']}: {it['corrupted_reasons']}")
        self.assertEqual(s12_map["holdout12_elias_p02_01"]["primary_outcome"], DecisionOutcome.ACCEPTED.value)
        self.assertEqual(s12_map["holdout12_elias_p02_01"]["primary_typst"], "[-pi, pi]")
        self.assertEqual(s12_map["holdout12_2504_p19_01"]["primary_outcome"], DecisionOutcome.ACCEPTED.value)
        self.assertEqual(s12_map["holdout12_2504_p19_01"]["primary_typst"], "b >= 2")
        self.assertEqual(s12_map["holdout12_2511_p25_03"]["matched_region_count"], 0)
        self.assertEqual(s12_map["holdout12_elias_p02_03"]["matched_region_count"], 0)
        self.assertNotEqual(s12_map["holdout12_2504_p19_02"]["primary_outcome"], DecisionOutcome.ACCEPTED.value)


if __name__ == "__main__":
    unittest.main()
