"""Isolated Stage 13 integrity manifest, holdout page rendering, and evaluation harness."""

from __future__ import annotations

import datetime as dt
import json
import subprocess
from pathlib import Path
from typing import Any

import pymupdf as fitz

from tests.stage10_reliability.harness import (
    STAGE8_DIR,
    STAGE9_FROZEN_ARTIFACTS,
    STAGE9_REPORT_DIR,
    STAGE10_REPORT_DIR,
    collect_hashes,
    compile_typst_to_png,
    is_corrupted_typst,
    render_crop_png,
    render_page_png,
    run_dataset_evaluation,
    sha256_file,
)
from tests.stage11_fidelity.harness import (
    PROTECTED_PRODUCTION_FILES,
    STAGE10_FROZEN_ARTIFACTS,
    STAGE11_HOLDOUT_DIR,
    STAGE11_REPORT_DIR,
    collect_environment_info,
)
from tests.stage12_geometry_isolation.harness import (
    STAGE4_FROZEN_ARTIFACTS,
    STAGE11_FROZEN_ARTIFACTS,
    STAGE12_HOLDOUT_DIR,
    STAGE12_REPORT_DIR,
)


STAGE13_TEST_DIR = Path("tests/stage13_semantic_boundary")
STAGE13_REPORT_DIR = Path("workspace/reports/stage13_semantic_boundary")
STAGE13_HOLDOUT_DIR = STAGE13_REPORT_DIR / "holdout_stage13"

STAGE12_POC_FILES: tuple[Path, ...] = tuple(sorted(STAGE8_DIR.glob("*.py")))

STAGE12_FROZEN_ARTIFACTS: tuple[Path, ...] = (
    STAGE12_REPORT_DIR / "stage12_final_report.md",
    STAGE12_REPORT_DIR / "architecture_review.md",
    STAGE12_REPORT_DIR / "root_cause_analysis.md",
    STAGE12_REPORT_DIR / "evaluation_summary.json",
    STAGE12_REPORT_DIR / "per_document_results.json",
    STAGE12_REPORT_DIR / "geometry_diagnostics.json",
    STAGE12_REPORT_DIR / "failure_catalog.json",
    STAGE12_REPORT_DIR / "performance_report.json",
    STAGE12_REPORT_DIR / "integrity_manifest.json",
    STAGE12_REPORT_DIR / "visual_review.md",
    STAGE12_REPORT_DIR / "visual_review" / "index.json",
    STAGE12_REPORT_DIR / "test_results.txt",
    STAGE12_HOLDOUT_DIR / "holdout_manifest.json",
    STAGE12_HOLDOUT_DIR / "holdout_ground_truth.json",
)

STAGE13_CANDIDATE_PDF_SPECS: tuple[dict[str, Any], ...] = (
    {
        "doc_id": "holdout13_nature_10053",
        "title": "Nature 2025 (s41586-025-10053-7 — Condensed Matter / Units nm & K)",
        "local_path": "/sdcard/Download/s41586-025-10053-7.pdf",
        "selected_pages": [3, 4],
    },
    {
        "doc_id": "holdout13_nature_09920",
        "title": "Nature 2025 (s41586-025-09920-0 — Physics / Units cm & GeV)",
        "local_path": "/sdcard/Download/s41586-025-09920-0.pdf",
        "selected_pages": [3],
    },
    {
        "doc_id": "holdout13_chapter12",
        "title": "Engineering Mechanics Chapter 12 (Units g, m, Hz)",
        "local_path": "/sdcard/Download/Chapter12.pdf",
        "selected_pages": [9],
    },
    {
        "doc_id": "holdout13_pnas_block",
        "title": "PNAS 2015 Block et al. (Units cm, °C, eV)",
        "local_path": "/sdcard/Download/PNAS-2015-Block.pdf",
        "selected_pages": [7, 9],
    },
)


def _git_output(args: list[str]) -> str:
    proc = subprocess.run(["git", *args], capture_output=True, text=True)
    return (proc.stdout or "").strip()


def build_stage13_integrity_manifest(
    *,
    poc_frozen_hashes: dict[str, str] | None = None,
    stage13_holdout_hashes: dict[str, str] | None = None,
    stage12_baseline_suite_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build or update Stage 13 integrity manifest without touching Stage 4-12 artifacts."""
    STAGE13_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = STAGE13_REPORT_DIR / "integrity_manifest.json"
    existing: dict[str, Any] = {}
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))

    db_paths = tuple(sorted(Path("workspace/progress").glob("*.db")))
    payload = {
        "stage": "stage13_semantic_boundary",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_branch": _git_output(["branch", "--show-current"]),
        "git_head_sha": _git_output(["rev-parse", "HEAD"]),
        "git_status_short_at_baseline": existing.get("git_status_short_at_baseline")
        or _git_output(["status", "--short"]).splitlines(),
        "git_diff_stat_at_baseline": existing.get("git_diff_stat_at_baseline")
        or _git_output(["diff", "--stat"]).splitlines(),
        "environment": collect_environment_info(),
        "baseline_test_inventory": {
            "stage12_test_results_file": str(STAGE12_REPORT_DIR / "test_results.txt"),
            "stage12_total_passing_tests": 160,
            "stage12_failures": 0,
            "stage12_errors": 0,
            "stage12_skipped": 0,
            "stage12_suite_baseline_run": (
                stage12_baseline_suite_result
                if stage12_baseline_suite_result is not None
                else existing.get("baseline_test_inventory", {}).get("stage12_suite_baseline_run")
            ),
        },
        "protected_production_files_sha256": collect_hashes(PROTECTED_PRODUCTION_FILES),
        "progress_db_sha256": collect_hashes(db_paths),
        "stage4_artifacts_sha256": collect_hashes(STAGE4_FROZEN_ARTIFACTS),
        "stage9_artifacts_sha256": collect_hashes(STAGE9_FROZEN_ARTIFACTS),
        "stage10_artifacts_sha256": collect_hashes(STAGE10_FROZEN_ARTIFACTS),
        "stage11_artifacts_sha256": collect_hashes(STAGE11_FROZEN_ARTIFACTS),
        "stage12_artifacts_sha256": collect_hashes(STAGE12_FROZEN_ARTIFACTS),
        "stage12_poc_baseline_sha256": existing.get("stage12_poc_baseline_sha256")
        or collect_hashes(STAGE12_POC_FILES),
        "stage13_poc_frozen_sha256": (
            poc_frozen_hashes
            if poc_frozen_hashes is not None
            else existing.get("stage13_poc_frozen_sha256")
        ),
        "stage13_holdout_frozen_sha256": (
            stage13_holdout_hashes
            if stage13_holdout_hashes is not None
            else existing.get("stage13_holdout_frozen_sha256")
        ),
    }
    manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def render_stage13_candidate_pages_only() -> list[dict[str, Any]]:
    """Render raw candidate pages & dump PyMuPDF text/font spans WITHOUT running extract_math_from_page."""
    pages_dir = STAGE13_HOLDOUT_DIR / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[dict[str, Any]] = []
    for spec in STAGE13_CANDIDATE_PDF_SPECS:
        pdf_path = Path(spec["local_path"])
        if not pdf_path.exists():
            raise FileNotFoundError(f"Stage 13 holdout PDF missing: {pdf_path}")
        with fitz.open(str(pdf_path)) as doc:
            for pno in spec["selected_pages"]:
                page = doc[pno - 1]
                out_png = pages_dir / f"{spec['doc_id']}_p{pno:02d}.png"
                page.get_pixmap(dpi=160, alpha=False).save(str(out_png))
                tdict = page.get_text("dict")
                lines_summary = []
                for blk in tdict.get("blocks", []):
                    if blk.get("type") != 0:
                        continue
                    for ln in blk.get("lines", []):
                        spans = ln.get("spans", [])
                        txt = "".join(sp.get("text", "") for sp in spans).strip()
                        fonts = sorted({f"{sp.get('font', '')}:{sp.get('size', 0):.1f}" for sp in spans})
                        if txt:
                            lines_summary.append(
                                {
                                    "bbox": [round(float(x), 2) for x in ln.get("bbox", (0, 0, 0, 0))],
                                    "text": txt[:200],
                                    "fonts": fonts,
                                }
                            )
                rendered.append(
                    {
                        "doc_id": spec["doc_id"],
                        "local_path": spec["local_path"],
                        "sha256": sha256_file(pdf_path),
                        "page_number": pno,
                        "page_rect": [round(float(x), 2) for x in page.rect],
                        "png_path": str(out_png),
                        "line_count": len(lines_summary),
                        "lines": lines_summary,
                    }
                )
    (STAGE13_HOLDOUT_DIR / "holdout13_candidate_lines_dump.json").write_text(
        json.dumps(rendered, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return rendered


if __name__ == "__main__":
    m = build_stage13_integrity_manifest()
    print(
        json.dumps(
            {
                "git_branch": m["git_branch"],
                "git_head_sha": m["git_head_sha"],
                "protected_production": len(m["protected_production_files_sha256"]),
                "progress_dbs": len(m["progress_db_sha256"]),
                "stage4": len(m["stage4_artifacts_sha256"]),
                "stage9": len(m["stage9_artifacts_sha256"]),
                "stage10": len(m["stage10_artifacts_sha256"]),
                "stage11": len(m["stage11_artifacts_sha256"]),
                "stage12": len(m["stage12_artifacts_sha256"]),
                "stage12_poc": len(m["stage12_poc_baseline_sha256"]),
            },
            indent=2,
        )
    )
