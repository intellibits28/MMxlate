"""Isolated Stage 11 evaluation, hash verification, Typst rendering, and 3-tier holdout harness."""

from __future__ import annotations

import datetime as dt
import json
import os
import platform
import shutil
import subprocess
import time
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


STAGE11_REPORT_DIR = Path("workspace/reports/stage11_fidelity_expansion")
STAGE11_HOLDOUT_DIR = STAGE11_REPORT_DIR / "holdout_stage11"

STAGE10_POC_FILES: tuple[Path, ...] = (
    STAGE8_DIR / "__init__.py",
    STAGE8_DIR / "builder.py",
    STAGE8_DIR / "cmex.py",
    STAGE8_DIR / "evaluator.py",
    STAGE8_DIR / "gate.py",
    STAGE8_DIR / "geometry.py",
    STAGE8_DIR / "models.py",
    STAGE8_DIR / "structures.py",
    STAGE8_DIR / "unicode_scripts.py",
)

STAGE10_FROZEN_ARTIFACTS: tuple[Path, ...] = (
    STAGE10_REPORT_DIR / "phase0_baseline.json",
    STAGE10_REPORT_DIR / "phase1_strict_gate.json",
    STAGE10_REPORT_DIR / "phase2_prose_performance.json",
    STAGE10_REPORT_DIR / "phase3_unicode_scripts.json",
    STAGE10_REPORT_DIR / "phase4_cmex_delimiters.json",
    STAGE10_REPORT_DIR / "stage9_regression_comparison.json",
    STAGE10_REPORT_DIR / "holdout_evaluation.json",
    STAGE10_REPORT_DIR / "visual_review_index.json",
    STAGE10_REPORT_DIR / "remediation_summary.md",
    STAGE10_REPORT_DIR / "holdout" / "holdout_manifest.json",
    STAGE10_REPORT_DIR / "holdout" / "holdout_ground_truth.json",
)

PROTECTED_PRODUCTION_FILES: tuple[Path, ...] = (
    Path("STYLE.md"),
    Path("parsers/pdf.py"),
    Path("exporters/pdf_exporter.py"),
    Path("exporters/override_registry.py"),
    Path("processors/mathematics.py"),
    Path("processors/math_ir.py"),
)

STAGE11_NEW_HOLDOUT_SPECS: tuple[dict[str, Any], ...] = (
    {
        "doc_id": "holdout11_calculus",
        "title": "Calculus For (Unused Local Textbook Holdout)",
        "local_path": "/sdcard/Download/Calculus_for.pdf",
        "selected_pages": [22],
    },
    {
        "doc_id": "holdout11_p196",
        "title": "p196 (Unused Local Scientific Paper Holdout)",
        "local_path": "/sdcard/Download/p196.pdf",
        "selected_pages": [4],
    },
)


def collect_environment_info() -> dict[str, Any]:
    typst_bin = shutil.which("typst")
    tess_bin = shutil.which("tesseract")
    typst_ver = None
    tess_ver = None
    tess_langs: list[str] = []
    if typst_bin:
        p = subprocess.run([typst_bin, "--version"], capture_output=True, text=True)
        typst_ver = (p.stdout or p.stderr or "").strip().splitlines()[0] if (p.stdout or p.stderr) else None
    if tess_bin:
        p = subprocess.run([tess_bin, "--version"], capture_output=True, text=True)
        tess_ver = (p.stdout or p.stderr or "").strip().splitlines()[0] if (p.stdout or p.stderr) else None
        lp = subprocess.run([tess_bin, "--list-langs"], capture_output=True, text=True)
        tess_langs = [
            ln.strip()
            for ln in (lp.stdout or lp.stderr or "").splitlines()[1:]
            if ln.strip()
        ]
    return {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "termux_prefix": os.environ.get("PREFIX"),
        "pymupdf_version": getattr(fitz, "__version__", "unknown"),
        "mupdf_version": getattr(fitz, "mupdf_version", "unknown"),
        "typst_binary": typst_bin,
        "typst_version": typst_ver,
        "tesseract_binary": tess_bin,
        "tesseract_version": tess_ver,
        "tesseract_languages": tess_langs,
    }


def render_stage11_holdout_pages() -> list[dict[str, Any]]:
    pages_dir = STAGE11_HOLDOUT_DIR / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[dict[str, Any]] = []
    for spec in STAGE11_NEW_HOLDOUT_SPECS:
        pdf_path = Path(spec["local_path"])
        if not pdf_path.exists():
            raise FileNotFoundError(f"Stage 11 holdout PDF missing: {pdf_path}")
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
                                    "text": txt[:160],
                                    "fonts": fonts,
                                }
                            )
                rendered.append(
                    {
                        "doc_id": spec["doc_id"],
                        "local_path": spec["local_path"],
                        "page_number": pno,
                        "page_rect": [round(float(x), 2) for x in page.rect],
                        "png_path": str(out_png),
                        "line_count": len(lines_summary),
                        "lines": lines_summary,
                    }
                )
    return rendered


def run_phase0_baseline() -> dict[str, Any]:
    STAGE11_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    poc_hashes = collect_hashes(STAGE10_POC_FILES)
    stage9_hashes = collect_hashes(STAGE9_FROZEN_ARTIFACTS)
    stage10_hashes = collect_hashes(STAGE10_FROZEN_ARTIFACTS)
    protected_hashes = collect_hashes(PROTECTED_PRODUCTION_FILES)
    db_paths = tuple(sorted(Path("workspace/progress").glob("*.db")))
    db_hashes = collect_hashes(db_paths)

    stage10_comp = json.loads((STAGE10_REPORT_DIR / "stage9_regression_comparison.json").read_text(encoding="utf-8"))
    stage10_hold = json.loads((STAGE10_REPORT_DIR / "holdout_evaluation.json").read_text(encoding="utf-8"))
    stage10_vis = json.loads((STAGE10_REPORT_DIR / "visual_review_index.json").read_text(encoding="utf-8"))

    holdout_pages = render_stage11_holdout_pages()

    payload = {
        "phase": "phase0_baseline",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "environment": collect_environment_info(),
        "stage10_poc_source_sha256": poc_hashes,
        "stage9_artifact_sha256": stage9_hashes,
        "stage10_artifact_sha256": stage10_hashes,
        "protected_files_sha256": protected_hashes,
        "progress_db_sha256": db_hashes,
        "existing_test_inventory": {
            "total_tests_before_stage11": 112,
            "stage8_poc_tests": 10,
            "stage9_validation_tests": 6,
            "stage10_reliability_tests": 25,
            "stage2_to_7_production_and_ir_tests": 71,
        },
        "capability_inventory_at_stage10": {
            "supported": [
                "digital_pdf_2d_glyph_geometry_and_rotation_cropbox_normalization",
                "two_column_gutter_detection",
                "2d_fraction_bars_and_nested_fractions",
                "2d_superscripts_subscripts_and_explicit_unicode_compat_scripts",
                "conservative_font_verified_cmex10_vertical_stacks_and_paired_tall_delimiters",
                "parentheses_brackets_braces_intervals_and_function_application",
                "delimited_and_borderless_matrices_with_empty_cells",
                "aligned_equations_with_strict_relation_alignment",
            ],
            "unsupported_or_blocked": [
                "mixed_font_inline_math_with_ordinary_font_operators_or_digits",
                "two_word_ordinary_font_prose_labels_SigmoidFunction_Longinputs",
                "orphan_vertical_bar_classification_and_abs_norm_inline_delimiters",
                "evidence_based_font_capability_registry_and_rpxmi_micro_sign",
                "radicals_square_roots_requiring_RadicalNode",
                "big_operators_sum_prod_integrals_requiring_BigOpNode",
                "limits_requiring_LimitNode",
                "mathematical_accents_requiring_AccentNode",
                "piecewise_functions_requiring_PiecewiseNode",
                "real_world_scanned_pdf_math",
            ],
        },
        "stage10_metrics_snapshot": {
            "stage9_regression": stage10_comp["totals_before_vs_after"],
            "stage10_holdout_summary": stage10_hold["summary"],
            "stage10_visual_review_count": len(stage10_vis["entries"]),
        },
        "stage11_new_holdout_pages_rendered": [
            {k: v for k, v in hp.items() if k != "lines"} for hp in holdout_pages
        ],
    }
    (STAGE11_REPORT_DIR / "phase0_baseline.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (STAGE11_HOLDOUT_DIR / "holdout11_page_lines_dump.json").write_text(
        json.dumps(holdout_pages, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return payload


if __name__ == "__main__":
    out = run_phase0_baseline()
    print(
        json.dumps(
            {
                "environment": out["environment"],
                "stage10_poc_files_hashed": len(out["stage10_poc_source_sha256"]),
                "stage9_artifacts_hashed": len(out["stage9_artifact_sha256"]),
                "stage10_artifacts_hashed": len(out["stage10_artifact_sha256"]),
                "stage11_holdout_pages": [p["png_path"] for p in out["stage11_new_holdout_pages_rendered"]],
            },
            indent=2,
        )
    )
