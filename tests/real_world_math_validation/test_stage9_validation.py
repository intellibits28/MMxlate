"""Stage 9 real-world mathematical PDF validation artifact and invariant tests."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path


REPORT_ROOT = Path("workspace/reports/stage9_real_world_validation")


@unittest.skipUnless(
    (REPORT_ROOT / "evaluation_summary.json").exists(),
    "Stage 9 validation artifacts not present locally",
)
class TestStage9RealWorldValidationArtifacts(unittest.TestCase):
    """Verify integrity, independence, metric separation, and isolation of Stage 9 artifacts."""

    def test_01_required_artifact_files_exist(self) -> None:
        required = (
            "dataset_manifest.json",
            "ground_truth.json",
            "evaluation_summary.json",
            "per_document_results.json",
            "failure_catalog.json",
            "performance_report.json",
            "architecture_review.md",
            "visual_review/index.json",
        )
        for rel in required:
            p = REPORT_ROOT / rel
            self.assertTrue(p.exists() and p.stat().st_size > 0, msg=f"Missing artifact: {p}")

    def test_02_dataset_manifest_checksums_and_diversity(self) -> None:
        manifest = json.loads((REPORT_ROOT / "dataset_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["document_count"], 5)
        self.assertEqual(manifest["total_selected_pages"], 10)
        layout_types = {d["layout_type"] for d in manifest["documents"]}
        self.assertEqual(len(layout_types), 5)

        for doc in manifest["documents"]:
            self.assertEqual(len(doc["sha256"]), 64)
            local_p = Path(doc["local_path"])
            if local_p.exists():
                h = hashlib.sha256(local_p.read_bytes()).hexdigest()
                self.assertEqual(h, doc["sha256"], msg=f"SHA-256 mismatch on {local_p}")
            for pg in doc["selected_pages"]:
                self.assertTrue(Path(pg["rendered_page_png"]).exists())
                self.assertGreater(len(pg["fonts_on_page"]), 0)

    def test_03_ground_truth_established_independently_with_crops(self) -> None:
        gt = json.loads((REPORT_ROOT / "ground_truth.json").read_text(encoding="utf-8"))
        self.assertTrue(gt["ground_truth_established_before_stage8_run"])
        self.assertEqual(gt["item_count"], len(gt["items"]))
        self.assertEqual(gt["item_count"], 25)
        for item in gt["items"]:
            self.assertTrue(Path(item["source_crop_path"]).exists(), msg=f"Missing crop {item['source_crop_path']}")
            self.assertEqual(len(item["source_bbox"]), 4)
            self.assertTrue(bool(item["original_expression"].strip()))

    def test_04_evaluation_summary_separates_all_dimensions_and_uncertainty(self) -> None:
        summary = json.loads((REPORT_ROOT / "evaluation_summary.json").read_text(encoding="utf-8"))
        self.assertTrue(summary["combined_score_omitted"])
        self.assertNotIn("overall_accuracy", summary)
        for sec in ("extraction_metrics", "ast_metrics", "semantic_metrics", "rendering_metrics", "uncertainty_metrics"):
            self.assertIn(sec, summary)

        # Confirm every metric carries numerator, denominator, percentage, coverage, methodology
        for sec in ("extraction_metrics", "ast_metrics", "semantic_metrics", "rendering_metrics"):
            for k, m in summary[sec].items():
                self.assertIn("numerator", m, msg=f"{sec}.{k}")
                self.assertIn("denominator", m, msg=f"{sec}.{k}")
                self.assertGreater(m["denominator"], 0, msg=f"{sec}.{k}")
                self.assertIn("percentage", m, msg=f"{sec}.{k}")
                self.assertIn("methodology", m, msg=f"{sec}.{k}")

        # Ambiguous/false_accepted cases must NEVER be silently counted as semantic success
        sem_ok = summary["semantic_metrics"]["exact_semantic_match_rate"]["numerator"]
        false_acc = summary["uncertainty_metrics"]["false_accepted_cases"]["numerator"]
        ambig = summary["uncertainty_metrics"]["ambiguity_outcomes_among_gt"]["numerator"]
        self.assertGreater(false_acc, 0)
        self.assertGreater(ambig, 0)
        self.assertLessEqual(sem_ok + false_acc + ambig, summary["dataset_totals"]["ground_truth_items"])

    def test_05_failure_catalog_and_visual_review_completeness(self) -> None:
        fc = json.loads((REPORT_ROOT / "failure_catalog.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(fc["failure_count"], 8)
        areas = " ".join(f["limitation_area"].lower() for f in fc["failures"])
        for kw in ("extensible", "non-math", "o(k", "big operators", "radicals", "piecewise", "accents", "scanned"):
            self.assertIn(kw, areas, msg=f"Missing Section 9 limitation coverage: {kw}")

        vis = json.loads((REPORT_ROOT / "visual_review" / "index.json").read_text(encoding="utf-8"))
        self.assertEqual(len(vis["pairs"]), 25)
        for p in vis["pairs"]:
            self.assertTrue(p["visual_inspection_performed"])
            self.assertTrue(Path(p["source_crop_png"]).exists())
            if p["rendered_output_png"] is not None:
                self.assertTrue(Path(p["rendered_output_png"]).exists())

    def test_06_performance_report_and_production_isolation(self) -> None:
        perf = json.loads((REPORT_ROOT / "performance_report.json").read_text(encoding="utf-8"))
        self.assertTrue(perf["all_pages_included_including_failed_and_ambiguous"])
        self.assertEqual(len(perf["per_page"]), 10)
        for pr in perf["per_page"]:
            self.assertGreater(pr["stage8_extract_ms"], 0.0)
            self.assertGreater(pr["stage8_peak_memory_bytes"], 0)
            self.assertIn("typst_compile_total_ms", pr)

        code = (
            "import sys\n"
            "import processors.mathematics\n"
            "import processors.math_ir\n"
            "import processors.math_extraction_poc\n"
            "import parsers.pdf\n"
            "import exporters.pdf_exporter\n"
            "assert 'tests.real_world_math_validation' not in sys.modules\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


if __name__ == "__main__":
    unittest.main()
