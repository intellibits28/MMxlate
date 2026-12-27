"""Isolated Stage 12 integrity manifest, holdout page rendering, and evaluation harness."""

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


STAGE12_TEST_DIR = Path("tests/stage12_geometry_isolation")
STAGE12_REPORT_DIR = Path("workspace/reports/stage12_geometry_isolation")
STAGE12_HOLDOUT_DIR = STAGE12_REPORT_DIR / "holdout_stage12"

STAGE11_POC_FILES: tuple[Path, ...] = tuple(sorted(STAGE8_DIR.glob("*.py")))

STAGE4_FROZEN_ARTIFACTS: tuple[Path, ...] = (
    Path("workspace/reports/stage4_math_regression/stage4_summary.json"),
)

STAGE11_FROZEN_ARTIFACTS: tuple[Path, ...] = (
    STAGE11_REPORT_DIR / "phase0_baseline.json",
    STAGE11_REPORT_DIR / "phase1_mixed_font_math.json",
    STAGE11_REPORT_DIR / "phase2_prose_labels.json",
    STAGE11_REPORT_DIR / "phase3_font_registry.json",
    STAGE11_REPORT_DIR / "phase4_structure_coverage.json",
    STAGE11_REPORT_DIR / "phase5_ocr_feasibility.json",
    STAGE11_REPORT_DIR / "font_capability_registry.json",
    STAGE11_REPORT_DIR / "baseline_comparison.json",
    STAGE11_REPORT_DIR / "evaluation_summary.json",
    STAGE11_REPORT_DIR / "per_document_results.json",
    STAGE11_REPORT_DIR / "failure_catalog.json",
    STAGE11_REPORT_DIR / "performance_report.json",
    STAGE11_REPORT_DIR / "visual_review" / "index.json",
    STAGE11_REPORT_DIR / "architecture_review.md",
    STAGE11_REPORT_DIR / "stage11_final_report.md",
    STAGE11_REPORT_DIR / "test_results.txt",
    STAGE11_HOLDOUT_DIR / "holdout_manifest.json",
    STAGE11_HOLDOUT_DIR / "holdout_ground_truth.json",
)

STAGE12_HOLDOUT_PDF_SPECS: tuple[dict[str, Any], ...] = (
    {
        "doc_id": "holdout12_arxiv_2511",
        "title": "arXiv 2511.14590v1 (Unused 2-Column Physics Holdout)",
        "local_path": "/sdcard/Download/2511.14590v1.pdf",
        "selected_pages": [25],
    },
    {
        "doc_id": "holdout12_isprs_elias",
        "title": "Elias 2020 ISPRS Annals (Unused CambriaMath/Times Holdout)",
        "local_path": "/sdcard/Download/20200331_Elias2020_ISPRS_Annals_fin_download.pdf",
        "selected_pages": [2],
    },
    {
        "doc_id": "holdout12_arxiv_2310",
        "title": "arXiv 2310.08560v2 (Unused 2-Column CMMI/CMR Holdout)",
        "local_path": "/sdcard/Download/2310.08560v2.pdf",
        "selected_pages": [6],
    },
)


def _git_output(args: list[str]) -> str:
    proc = subprocess.run(["git", *args], capture_output=True, text=True)
    return (proc.stdout or "").strip()


def build_integrity_manifest(
    *,
    poc_frozen_hashes: dict[str, str] | None = None,
    stage12_holdout_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build or update Stage 12 integrity manifest cleanly without altering previous artifacts."""
    STAGE12_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = STAGE12_REPORT_DIR / "integrity_manifest.json"
    existing: dict[str, Any] = {}
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))

    db_paths = tuple(sorted(Path("workspace/progress").glob("*.db")))
    payload = {
        "stage": "stage12_geometry_isolation",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_branch": _git_output(["branch", "--show-current"]),
        "git_head_sha": _git_output(["rev-parse", "HEAD"]),
        "git_status_short_at_baseline": existing.get("git_status_short_at_baseline")
        or _git_output(["status", "--short"]).splitlines(),
        "environment": collect_environment_info(),
        "baseline_test_inventory": {
            "stage11_test_results_file": str(STAGE11_REPORT_DIR / "test_results.txt"),
            "stage11_total_passing_tests": 139,
            "stage11_failures": 0,
            "stage11_errors": 0,
            "stage11_skipped": 0,
        },
        "protected_production_files_sha256": collect_hashes(PROTECTED_PRODUCTION_FILES),
        "progress_db_sha256": collect_hashes(db_paths),
        "stage4_artifacts_sha256": collect_hashes(STAGE4_FROZEN_ARTIFACTS),
        "stage9_artifacts_sha256": collect_hashes(STAGE9_FROZEN_ARTIFACTS),
        "stage10_artifacts_sha256": collect_hashes(STAGE10_FROZEN_ARTIFACTS),
        "stage11_artifacts_sha256": collect_hashes(STAGE11_FROZEN_ARTIFACTS),
        "stage11_poc_baseline_sha256": existing.get("stage11_poc_baseline_sha256")
        or collect_hashes(STAGE11_POC_FILES),
        "stage12_poc_frozen_sha256": (
            poc_frozen_hashes
            if poc_frozen_hashes is not None
            else existing.get("stage12_poc_frozen_sha256")
        ),
        "stage12_holdout_frozen_sha256": (
            stage12_holdout_hashes
            if stage12_holdout_hashes is not None
            else existing.get("stage12_holdout_frozen_sha256")
        ),
    }
    manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def render_stage12_holdout_pages_only() -> list[dict[str, Any]]:
    """Render raw holdout pages and dump PyMuPDF text lines/vector lines WITHOUT running extract_math_from_page."""
    pages_dir = STAGE12_HOLDOUT_DIR / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[dict[str, Any]] = []
    for spec in STAGE12_HOLDOUT_PDF_SPECS:
        pdf_path = Path(spec["local_path"])
        if not pdf_path.exists():
            raise FileNotFoundError(f"Stage 12 holdout PDF missing: {pdf_path}")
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
                        fonts = sorted({sp.get("font", "") for sp in spans})
                        if txt:
                            lines_summary.append(
                                {
                                    "bbox": [round(float(x), 1) for x in ln.get("bbox", (0, 0, 0, 0))],
                                    "text": txt[:180],
                                    "fonts": fonts,
                                }
                            )
                hbars = []
                for dr in page.get_drawings():
                    r = dr.get("rect")
                    if r is not None and r.width >= 4.0 and r.height <= 3.5:
                        hbars.append([round(float(r.x0), 1), round(float(r.y0), 1), round(float(r.x1), 1), round(float(r.y1), 1)])
                rendered.append(
                    {
                        "doc_id": spec["doc_id"],
                        "local_path": spec["local_path"],
                        "sha256": sha256_file(pdf_path),
                        "page_number": pno,
                        "page_rect": [round(float(x), 2) for x in page.rect],
                        "png_path": str(out_png),
                        "line_count": len(lines_summary),
                        "hbar_count": len(hbars),
                        "lines": lines_summary,
                        "hbars": hbars,
                    }
                )
    (STAGE12_HOLDOUT_DIR / "holdout12_page_lines_dump.json").write_text(
        json.dumps(rendered, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return rendered


if __name__ == "__main__":
    m = build_integrity_manifest()
    print(
        json.dumps(
            {
                "git_branch": m["git_branch"],
                "protected_production": len(m["protected_production_files_sha256"]),
                "progress_dbs": len(m["progress_db_sha256"]),
                "stage9": len(m["stage9_artifacts_sha256"]),
                "stage10": len(m["stage10_artifacts_sha256"]),
                "stage11": len(m["stage11_artifacts_sha256"]),
                "stage11_poc": len(m["stage11_poc_baseline_sha256"]),
            },
            indent=2,
        )
    )
