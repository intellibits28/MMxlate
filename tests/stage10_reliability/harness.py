"""Isolated Stage 10 evaluation, hash verification, Typst rendering, and holdout harness."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any

import pymupdf as fitz

from processors.math_extraction_poc.builder import extract_math_from_page
from processors.math_extraction_poc.models import DecisionOutcome
from processors.math_ir import math_ir_to_json, validate_math_ir


STAGE8_DIR = Path("processors/math_extraction_poc")
STAGE9_REPORT_DIR = Path("workspace/reports/stage9_real_world_validation")
STAGE10_REPORT_DIR = Path("workspace/reports/stage10_reliability_remediation")

STAGE8_FILES: tuple[Path, ...] = (
    STAGE8_DIR / "__init__.py",
    STAGE8_DIR / "builder.py",
    STAGE8_DIR / "evaluator.py",
    STAGE8_DIR / "geometry.py",
    STAGE8_DIR / "models.py",
    STAGE8_DIR / "structures.py",
)

STAGE9_FROZEN_ARTIFACTS: tuple[Path, ...] = (
    STAGE9_REPORT_DIR / "dataset_manifest.json",
    STAGE9_REPORT_DIR / "ground_truth.json",
    STAGE9_REPORT_DIR / "raw_extraction_trace.json",
    STAGE9_REPORT_DIR / "evaluation_summary.json",
    STAGE9_REPORT_DIR / "per_document_results.json",
    STAGE9_REPORT_DIR / "failure_catalog.json",
    STAGE9_REPORT_DIR / "performance_report.json",
    STAGE9_REPORT_DIR / "architecture_review.md",
    STAGE9_REPORT_DIR / "visual_review" / "index.json",
)

HOLDOUT_PDF_SPECS: tuple[dict[str, Any], ...] = (
    {
        "doc_id": "holdout_sensors_2020",
        "title": "Sensors 2020 Real-World Holdout PDF",
        "local_path": "/sdcard/Download/sensors-20-04799.pdf",
        "selected_pages": [8, 11],
    },
    {
        "doc_id": "holdout_arxiv_2502",
        "title": "arXiv 2502.02533v2 Real-World Holdout PDF",
        "local_path": "/sdcard/Download/2502.02533v2.pdf",
        "selected_pages": [5, 6],
    },
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_hashes(paths: tuple[Path, ...]) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Missing protected file: {p}")
        out[str(p)] = sha256_file(p)
    return out


def rect_overlap_min(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ba = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / min(aa, ba)


def rect_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ba = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, aa + ba - inter)


def _norm_token(s: str) -> str:
    return "".join(ch for ch in (s or "") if not ch.isspace())


def render_page_png(pdf_path: Path, page_number: int, out_png: Path, dpi: int = 180) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    with fitz.open(str(pdf_path)) as doc:
        page = doc[page_number - 1]
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        pix.save(str(out_png))


def render_crop_png(
    pdf_path: Path,
    page_number: int,
    bbox: tuple[float, float, float, float],
    out_png: Path,
    pad: float = 10.0,
    dpi: int = 220,
) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    with fitz.open(str(pdf_path)) as doc:
        page = doc[page_number - 1]
        r = fitz.Rect(bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad) & page.rect
        pix = page.get_pixmap(dpi=dpi, clip=r, alpha=False)
        pix.save(str(out_png))


def compile_typst_to_png(
    typst_math: str,
    out_png: Path,
    typst_bin: str | None = None,
    dpi: int = 220,
) -> tuple[bool, float, str | None]:
    tbin = typst_bin or shutil.which("typst")
    if not tbin:
        return False, 0.0, "typst binary not found"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        typ_file = td_p / "eq.typ"
        out_pdf = td_p / "eq.pdf"
        typ_file.write_text(
            "#set page(width: auto, height: auto, margin: 12pt)\n"
            "#set text(size: 12pt)\n"
            f"$ {typst_math} $\n",
            encoding="utf-8",
        )
        t0 = time.perf_counter()
        proc = subprocess.run([tbin, "compile", str(typ_file), str(out_pdf)], capture_output=True, text=True)
        ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0 or not out_pdf.exists():
            return False, ms, proc.stderr.strip()
        with fitz.open(str(out_pdf)) as rdoc:
            rdoc[0].get_pixmap(dpi=dpi, alpha=False).save(str(out_png))
        return True, ms, None


def is_corrupted_typst(typst_output: str) -> tuple[bool, list[str]]:
    """Detect unmistakable Stage 9 corruption patterns in Typst output."""
    reasons: list[str] = []
    if not typst_output:
        return False, reasons
    for ch in typst_output:
        cp = ord(ch)
        if cp < 0x20 and ch not in ("\n", "\r", "\t"):
            reasons.append(f"control_char_U+{cp:04X}")
        elif 0xE000 <= cp <= 0xF8FF:
            reasons.append(f"pua_char_U+{cp:04X}")
        elif cp in (0x207B, 0x1DBB, 0x00B2, 0x2080, 0x2081, 0x2082, 0x1D62):
            reasons.append(f"unnormalized_compat_script_U+{cp:04X}")
        elif cp == 0x0177:
            reasons.append("precomposed_accent_U+0177")
        elif cp in (0x00BC, 0x00F0, 0x00DE, 0x00FE, 0xFB00, 0xFB01, 0xFB02, 0xFB03, 0xFB04):
            reasons.append(f"publisher_mojibake_U+{cp:04X}")
    if "__" in typst_output or "_ " in typst_output or typst_output.startswith("_"):
        reasons.append("bare_underscore_token")
    if "root(" not in typst_output and "sqrt(" not in typst_output and "\u221a" in typst_output:
        reasons.append("raw_radical_glyph")
    # Unbalanced parens/brackets
    if typst_output.count("(") != typst_output.count(")"):
        reasons.append("unbalanced_parentheses")
    if typst_output.count("[") != typst_output.count("]"):
        reasons.append("unbalanced_brackets")
    return len(reasons) > 0, sorted(set(reasons))


def run_dataset_evaluation(
    manifest_path: Path,
    ground_truth_path: Path,
    rendered_dir: Path | None = None,
    render_accepted: bool = False,
) -> dict[str, Any]:
    """Run current Stage 10 PoC extraction against a frozen manifest + ground truth JSON."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    gt_payload = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    gt_items = gt_payload["items"]

    gt_by_page: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for item in gt_items:
        gt_by_page.setdefault((item["doc_id"], int(item["page_number"])), []).append(item)

    typst_bin = shutil.which("typst")
    page_runs: list[dict[str, Any]] = []
    item_results: list[dict[str, Any]] = []

    for doc_info in manifest["documents"]:
        doc_id = doc_info["doc_id"]
        pdf_path = Path(doc_info["local_path"])
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        with fitz.open(str(pdf_path)) as doc:
            for pinfo in doc_info["selected_pages"]:
                pno = int(pinfo["page_number"])
                page = doc[pno - 1]
                tracemalloc.start()
                t0 = time.perf_counter()
                res = extract_math_from_page(page, page_number=pno)
                extract_ms = (time.perf_counter() - t0) * 1000.0
                _, peak_bytes = tracemalloc.get_traced_memory()
                tracemalloc.stop()

                outcome_counts: dict[str, int] = {}
                for reg in res.regions:
                    outcome_counts[reg.outcome] = outcome_counts.get(reg.outcome, 0) + 1

                page_runs.append(
                    {
                        "doc_id": doc_id,
                        "page_number": pno,
                        "region_count": len(res.regions),
                        "decision_count": len(res.all_decisions),
                        "outcome_counts": outcome_counts,
                        "detected_columns": res.metadata.column_count,
                        "body_font_size": res.metadata.body_font_size,
                        "extract_ms": round(extract_ms, 3),
                        "peak_memory_kib": round(peak_bytes / 1024.0, 2),
                    }
                )

                for gt_item in gt_by_page.get((doc_id, pno), []):
                    gt_bb = tuple(float(v) for v in gt_item["source_bbox"])
                    overlapping = []
                    for reg in res.regions:
                        ov = rect_overlap_min(gt_bb, reg.bbox)
                        iou = rect_iou(gt_bb, reg.bbox)
                        if ov >= 0.15 or iou >= 0.08:
                            overlapping.append((ov + iou, reg))
                    overlapping.sort(key=lambda pair: pair[0], reverse=True)
                    matched = [pair[1] for pair in overlapping]
                    primary = matched[0] if matched else None

                    json_ok: bool | None = None
                    typst_ok: bool | None = None
                    typst_err: str | None = None
                    rendered_png: str | None = None
                    typst_ms = 0.0

                    if primary is not None and primary.expression is not None and primary.typst_output:
                        val_errs = validate_math_ir(primary.expression, strict=False)
                        j_str = math_ir_to_json(primary.expression)
                        json_ok = len(val_errs) == 0 and len(j_str) > 0
                        if render_accepted and rendered_dir is not None and primary.outcome == DecisionOutcome.ACCEPTED.value:
                            out_png = rendered_dir / f"{gt_item['item_id']}.png"
                            typst_ok, typst_ms, typst_err = compile_typst_to_png(
                                primary.typst_output, out_png, typst_bin=typst_bin
                            )
                            if typst_ok:
                                rendered_png = str(out_png)

                    primary_outcome = primary.outcome if primary is not None else "no_region_matched"
                    primary_typst = primary.typst_output if primary is not None else None
                    corrupted, corrupt_reasons = is_corrupted_typst(primary_typst or "")

                    item_results.append(
                        {
                            "item_id": gt_item["item_id"],
                            "doc_id": doc_id,
                            "page_number": pno,
                            "source_bbox": list(gt_bb),
                            "reference_typst": gt_item.get("reference_typst"),
                            "matched_region_count": len(matched),
                            "primary_region_id": primary.region_id if primary else None,
                            "primary_outcome": primary_outcome,
                            "primary_uncertainty_reason": primary.uncertainty_reason if primary else None,
                            "primary_source_text": primary.source_text if primary else None,
                            "primary_typst": primary_typst,
                            "matched_regions": [
                                {
                                    "region_id": r.region_id,
                                    "bbox": [round(float(x), 2) for x in r.bbox],
                                    "is_inline": r.is_inline,
                                    "outcome": r.outcome,
                                    "uncertainty_reason": r.uncertainty_reason,
                                    "source_text": r.source_text,
                                    "typst_output": r.typst_output,
                                    "root_node_type": type(r.expression.root).__name__ if r.expression else None,
                                    "decisions": [
                                        {
                                            "candidate_type": d.candidate_type,
                                            "outcome": d.outcome,
                                            "uncertainty_reason": d.uncertainty_reason,
                                            "evidence": d.evidence,
                                        }
                                        for d in r.decisions
                                    ],
                                }
                                for r in matched
                            ],
                            "json_roundtrip_ok": json_ok,
                            "typst_compile_ok": typst_ok,
                            "typst_compile_err": typst_err,
                            "typst_compile_ms": round(typst_ms, 3),
                            "rendered_png": rendered_png,
                            "corrupted_typst_detected": corrupted,
                            "corrupted_reasons": corrupt_reasons,
                        }
                    )

    total_ms = sum(p["extract_ms"] for p in page_runs)
    max_mem = max((p["peak_memory_kib"] for p in page_runs), default=0.0)
    outcomes: dict[str, int] = {}
    for it in item_results:
        o = it["primary_outcome"]
        outcomes[o] = outcomes.get(o, 0) + 1

    return {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "environment": {
            "python_version": platform.python_version(),
            "pymupdf_version": getattr(fitz, "__version__", "unknown"),
            "typst_available": typst_bin is not None,
        },
        "summary": {
            "item_count": len(item_results),
            "page_count": len(page_runs),
            "primary_outcome_counts": outcomes,
            "total_extract_ms": round(total_ms, 3),
            "max_peak_memory_kib": round(max_mem, 2),
        },
        "page_runs": page_runs,
        "items": item_results,
    }


def render_holdout_pages() -> list[dict[str, Any]]:
    """Render the 4 unseen holdout pages and dump text blocks with bboxes to help build GT."""
    pages_dir = STAGE10_REPORT_DIR / "holdout" / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[dict[str, Any]] = []
    for spec in HOLDOUT_PDF_SPECS:
        pdf_path = Path(spec["local_path"])
        if not pdf_path.exists():
            raise FileNotFoundError(f"Holdout PDF missing: {pdf_path}")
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
                                    "text": txt[:140],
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
    """Execute Phase 0: record hashes, verify frozen Stage 9 baseline, and render holdout pages."""
    STAGE10_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stage8_hashes = collect_hashes(STAGE8_FILES)
    stage9_hashes = collect_hashes(STAGE9_FROZEN_ARTIFACTS)

    frozen_eval = run_dataset_evaluation(
        STAGE9_REPORT_DIR / "dataset_manifest.json",
        STAGE9_REPORT_DIR / "ground_truth.json",
        rendered_dir=None,
        render_accepted=False,
    )
    stage9_summary = json.loads((STAGE9_REPORT_DIR / "evaluation_summary.json").read_text(encoding="utf-8"))
    stage9_per_doc = json.loads((STAGE9_REPORT_DIR / "per_document_results.json").read_text(encoding="utf-8"))
    stage9_by_id = {
        it["item_id"]: it
        for doc_entry in stage9_per_doc["documents"]
        for it in doc_entry["items"]
    }

    item_deltas = []
    for it in frozen_eval["items"]:
        s9 = stage9_by_id[it["item_id"]]
        s9_outcome = s9.get("uncertain_outcome_observed") or "accepted"
        item_deltas.append(
            {
                "item_id": it["item_id"],
                "stage9_recorded_outcome": s9_outcome,
                "stage10_phase0_outcome": it["primary_outcome"],
                "matches_frozen": s9_outcome == it["primary_outcome"],
                "stage9_false_accepted": bool(s9.get("false_accepted")),
            }
        )

    holdout_pages = render_holdout_pages()

    payload = {
        "phase": "phase0_baseline",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "stage8_source_sha256": stage8_hashes,
        "stage9_artifact_sha256": stage9_hashes,
        "stage9_frozen_totals": stage9_summary["dataset_totals"],
        "stage9_extraction_metrics": stage9_summary["extraction_metrics"],
        "phase0_rerun_summary": frozen_eval["summary"],
        "phase0_page_runs": frozen_eval["page_runs"],
        "phase0_item_comparison": item_deltas,
        "all_outcomes_match_frozen": all(d["matches_frozen"] for d in item_deltas),
        "holdout_pages_rendered": [
            {k: v for k, v in hp.items() if k != "lines"} for hp in holdout_pages
        ],
    }
    (STAGE10_REPORT_DIR / "phase0_baseline.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (STAGE10_REPORT_DIR / "holdout" / "holdout_page_lines_dump.json").write_text(
        json.dumps(holdout_pages, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return payload


if __name__ == "__main__":
    out = run_phase0_baseline()
    print(
        json.dumps(
            {
                "all_outcomes_match_frozen": out["all_outcomes_match_frozen"],
                "phase0_rerun_summary": out["phase0_rerun_summary"],
                "holdout_pages": [p["png_path"] for p in out["holdout_pages_rendered"]],
            },
            indent=2,
        )
    )
