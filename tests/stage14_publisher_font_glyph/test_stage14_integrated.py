"""Stage 14 integrated verification suite: deliverables, preserved Stage 13/prior baselines, and frozen hashes."""

from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

from processors.math_extraction_poc import DecisionOutcome
from tests.stage10_reliability.harness import run_dataset_evaluation, sha256_file
from tests.stage14_publisher_font_glyph.harness import (
    STAGE13_HOLDOUT_DIR,
    STAGE13_REPORT_DIR,
    STAGE14_HOLDOUT_DIR,
    STAGE14_REPORT_DIR,
)


def _read_sha256_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        digest, rel = s.split("  ", 1)
        out[rel] = digest
    return out


class Stage14IntegratedTests(unittest.TestCase):
    def test_01_protected_prior_baselines_and_stage14_freezes_intact(self) -> None:
        m13 = json.loads((STAGE13_REPORT_DIR / "integrity_manifest.json").read_text(encoding="utf-8"))
        # Every Stage 13 manifest section EXCEPT live stage13_poc_frozen_sha256 must match verbatim
        for section in (
            "protected_production_files_sha256",
            "progress_db_sha256",
            "stage4_artifacts_sha256",
            "stage9_artifacts_sha256",
            "stage10_artifacts_sha256",
            "stage11_artifacts_sha256",
            "stage12_artifacts_sha256",
            "stage13_holdout_frozen_sha256",
        ):
            entries = m13[section]
            self.assertGreater(len(entries), 0, section)
            for rel, expected in entries.items():
                self.assertEqual(sha256_file(Path(rel)), expected, f"Mismatch in {section}: {rel}")

        # Stage 13 snapshot copy must match stage13_poc_frozen_sha256 verbatim
        snap_dir = STAGE14_REPORT_DIR / "stage13_poc_snapshot"
        for rel, expected in m13["stage13_poc_frozen_sha256"].items():
            snap_file = snap_dir / Path(rel).name
            self.assertTrue(snap_file.exists(), str(snap_file))
            self.assertEqual(sha256_file(snap_file), expected, str(snap_file))

        # Stage 13 post-completion detached checksum & 59-file artifact snapshot must still verify cleanly
        p1 = subprocess.run(
            ["sha256sum", "-c", "--strict", str(STAGE13_REPORT_DIR / "post_completion_integrity_record.sha256")],
            capture_output=True,
            text=True,
        )
        self.assertEqual(p1.returncode, 0, p1.stdout + p1.stderr)
        p2 = subprocess.run(
            ["sha256sum", "-c", "--strict", str(STAGE13_REPORT_DIR / "post_completion_artifacts.sha256")],
            capture_output=True,
            text=True,
        )
        self.assertEqual(p2.returncode, 0, p2.stdout + p2.stderr)

        # Live PoC matches Stage 14 frozen hashes, and Stage 14 holdout matches freeze
        poc_frozen = _read_sha256_file(STAGE14_REPORT_DIR / "stage14_poc_frozen.sha256")
        self.assertEqual(len(poc_frozen), 11)
        for rel, expected in poc_frozen.items():
            self.assertEqual(sha256_file(Path(rel)), expected, rel)

        h_frozen = _read_sha256_file(STAGE14_HOLDOUT_DIR / "holdout_freeze.sha256")
        self.assertEqual(len(h_frozen), 19)
        for rel, expected in h_frozen.items():
            self.assertEqual(sha256_file(Path(rel)), expected, rel)

    def test_02_all_deliverables_and_visual_review_valid(self) -> None:
        required_files = (
            "stage14_final_report.md",
            "root_cause_analysis.md",
            "architecture_review.md",
            "evaluation_summary.md",
            "evaluation_summary.json",
            "per_document_results.md",
            "per_document_results.json",
            "failure_catalog.md",
            "failure_catalog.json",
            "performance_report.md",
            "performance_report.json",
            "visual_review.md",
            "visual_review/index.json",
            "integrity_manifest.json",
            "phase0_baseline.json",
            "phase0_test_summary.json",
            "phase4_raw_eval.json",
            "root_cause_diagnostics_pre_fix.json",
            "stage14_poc_frozen.sha256",
            "stage14_artifacts.sha256",
            "stage14_artifacts_record.sha256",
        )
        for rel in required_files:
            p = STAGE14_REPORT_DIR / rel
            self.assertTrue(p.exists(), f"Missing Stage 14 deliverable: {p}")
            text = p.read_text(encoding="utf-8")
            self.assertGreater(len(text.strip()), 20, str(p))
            if rel.endswith(".json"):
                json.loads(text)

        vis = json.loads((STAGE14_REPORT_DIR / "visual_review" / "index.json").read_text(encoding="utf-8"))
        for entry in vis["entries"]:
            self.assertTrue(entry["visual_inspection_performed"], entry["item_id"])
            if entry["status"] != "accepted":
                self.assertEqual(entry["visual_verdict"], "not_rendered", entry["item_id"])

        final_txt = (STAGE14_REPORT_DIR / "stage14_final_report.md").read_text(encoding="utf-8")
        self.assertIn("Deferred: Gemini OCR fallback — separate future scope; not evaluated or implemented in Stage 14.", final_txt)
        self.assertIn("NOT production-ready", final_txt)

    def test_03_stage13_diagnostic_failures_fixed_and_stage14_holdout_zero_false_accepts(self) -> None:
        if not Path("/sdcard/Download/PNAS-2015-Block.pdf").exists():
            self.skipTest("Local holdout PDFs unavailable")

        s13 = run_dataset_evaluation(
            STAGE13_HOLDOUT_DIR / "holdout_manifest.json",
            STAGE13_HOLDOUT_DIR / "holdout_ground_truth.json",
            render_accepted=False,
        )
        s13_map = {it["item_id"]: it for it in s13["items"]}
        self.assertEqual(s13_map["holdout13_nat10053_p03_02"]["primary_outcome"], DecisionOutcome.ACCEPTED.value)
        self.assertEqual(s13_map["holdout13_nat10053_p03_02"]["primary_typst"], "g_0 = 2")
        self.assertEqual(s13_map["holdout13_pnas_p09_01"]["primary_outcome"], DecisionOutcome.ACCEPTED.value)
        self.assertEqual(s13_map["holdout13_pnas_p09_01"]["primary_typst"], "P < 0.05")
        self.assertEqual(s13_map["holdout13_nat09920_p03_01"]["primary_typst"], "abs(y) < 1")

        s14 = run_dataset_evaluation(
            STAGE14_HOLDOUT_DIR / "holdout_manifest.json",
            STAGE14_HOLDOUT_DIR / "holdout_ground_truth.json",
            render_accepted=False,
        )
        for it in s14["items"]:
            self.assertFalse(it["corrupted_typst_detected"], it["item_id"])
            if it["item_id"] in (
                "holdout14_fphy_p03_03",
                "holdout14_pccp_p04_01",
                "holdout14_kumar_p01_01",
                "holdout14_kumar_p04_02",
                "holdout14_2310_p04_01",
                "holdout14_2310_p04_02",
                "holdout14_pccp_p03_02",
                "holdout14_pccp_p06_01",
            ):
                self.assertNotEqual(it["primary_outcome"], DecisionOutcome.ACCEPTED.value, it["item_id"])


if __name__ == "__main__":
    unittest.main()
