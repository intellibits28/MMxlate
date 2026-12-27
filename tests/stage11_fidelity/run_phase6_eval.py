"""Phase 6 integrated 3-tier evaluation runner (Stage 9, Stage 10 holdout, Stage 11 holdout)."""

from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path
from typing import Any

import pymupdf as fitz

from processors.math_extraction_poc import DecisionOutcome, extract_math_from_page
from tests.stage10_reliability.harness import (
    STAGE9_REPORT_DIR,
    STAGE10_REPORT_DIR,
    is_corrupted_typst,
    run_dataset_evaluation,
)
from tests.stage11_fidelity.harness import STAGE11_HOLDOUT_DIR, STAGE11_REPORT_DIR


def _audit_pages_for_tier(manifest_path: Path) -> dict[str, Any]:
    """Run direct extract_math_from_page (no tracemalloc) to inspect all page-wide accepted regions and raw timings."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pages: list[dict[str, Any]] = []
    total_regions = 0
    total_accepted = 0
    corrupted_accepted: list[dict[str, Any]] = []
    raw_bar_accepted: list[dict[str, Any]] = []
    prose_label_leaks: list[dict[str, Any]] = []

    forbidden_labels = ("S i g m o i d", "L o n g")
    for doc_info in manifest["documents"]:
        doc_id = doc_info["doc_id"]
        pdf_path = Path(doc_info["local_path"])
        with fitz.open(str(pdf_path)) as doc:
            for pinfo in doc_info["selected_pages"]:
                pno = int(pinfo["page_number"])
                page = doc[pno - 1]
                t0 = time.perf_counter()
                res = extract_math_from_page(page, page_number=pno)
                raw_ms = (time.perf_counter() - t0) * 1000.0
                total_regions += len(res.regions)
                acc_regions = [r for r in res.regions if r.outcome == DecisionOutcome.ACCEPTED.value]
                total_accepted += len(acc_regions)

                for r in acc_regions:
                    t_out = r.typst_output or ""
                    corrupted, reasons = is_corrupted_typst(t_out)
                    if corrupted:
                        corrupted_accepted.append(
                            {
                                "doc_id": doc_id,
                                "page_number": pno,
                                "region_id": r.region_id,
                                "typst": t_out,
                                "reasons": reasons,
                            }
                        )
                    if 'italic("|")' in t_out or ('"|"' in t_out and "mat(" not in t_out):
                        raw_bar_accepted.append(
                            {
                                "doc_id": doc_id,
                                "page_number": pno,
                                "region_id": r.region_id,
                                "typst": t_out,
                            }
                        )
                    if any(lbl in t_out for lbl in forbidden_labels):
                        prose_label_leaks.append(
                            {
                                "doc_id": doc_id,
                                "page_number": pno,
                                "region_id": r.region_id,
                                "typst": t_out,
                            }
                        )
                pages.append(
                    {
                        "doc_id": doc_id,
                        "page_number": pno,
                        "raw_extract_ms": round(raw_ms, 3),
                        "total_regions": len(res.regions),
                        "accepted_regions": len(acc_regions),
                        "accepted_typst_samples": [
                            {
                                "region_id": r.region_id,
                                "bbox": [round(float(v), 2) for v in r.bbox],
                                "is_inline": r.is_inline,
                                "typst": r.typst_output,
                            }
                            for r in acc_regions
                        ],
                    }
                )
    return {
        "page_count": len(pages),
        "total_regions": total_regions,
        "total_accepted_regions": total_accepted,
        "corrupted_accepted_count": len(corrupted_accepted),
        "corrupted_accepted": corrupted_accepted,
        "raw_bar_accepted_count": len(raw_bar_accepted),
        "raw_bar_accepted": raw_bar_accepted,
        "prose_label_leak_count": len(prose_label_leaks),
        "prose_label_leaks": prose_label_leaks,
        "pages": pages,
    }


def _enrich_source_crops(eval_result: dict[str, Any], gt_path: Path, default_crop_dir: Path | None) -> None:
    gt_payload = json.loads(gt_path.read_text(encoding="utf-8"))
    by_id = {it["item_id"]: it for it in gt_payload["items"]}
    for item in eval_result["items"]:
        gt_item = by_id[item["item_id"]]
        crop_path = gt_item.get("source_crop_path")
        if not crop_path and default_crop_dir is not None:
            cand = default_crop_dir / f"{item['item_id']}.png"
            if cand.exists():
                crop_path = str(cand)
        item["source_crop_path"] = crop_path
        item["expected_outcome"] = gt_item.get("expected_outcome")


def _visual_disk_footprint_bytes(vis_dir: Path) -> dict[str, Any]:
    files = [p for p in vis_dir.rglob("*.png") if p.is_file()] if vis_dir.exists() else []
    total_bytes = sum(p.stat().st_size for p in files)
    return {
        "png_count": len(files),
        "total_bytes": total_bytes,
        "total_kib": round(total_bytes / 1024.0, 2),
    }


def run_phase6() -> dict[str, Any]:
    vis_root = STAGE11_REPORT_DIR / "visual_review"
    s9_manifest = STAGE9_REPORT_DIR / "dataset_manifest.json"
    s9_gt = STAGE9_REPORT_DIR / "ground_truth.json"
    s10_manifest = STAGE10_REPORT_DIR / "holdout" / "holdout_manifest.json"
    s10_gt = STAGE10_REPORT_DIR / "holdout" / "holdout_ground_truth.json"
    s11_manifest = STAGE11_HOLDOUT_DIR / "holdout_manifest.json"
    s11_gt = STAGE11_HOLDOUT_DIR / "holdout_ground_truth.json"

    s9_eval = run_dataset_evaluation(
        s9_manifest,
        s9_gt,
        rendered_dir=vis_root / "stage9_accepted",
        render_accepted=True,
    )
    _enrich_source_crops(s9_eval, s9_gt, STAGE9_REPORT_DIR / "source_crops")

    s10_eval = run_dataset_evaluation(
        s10_manifest,
        s10_gt,
        rendered_dir=vis_root / "stage10_holdout_accepted",
        render_accepted=True,
    )
    _enrich_source_crops(s10_eval, s10_gt, STAGE10_REPORT_DIR / "holdout" / "source_crops")

    s11_eval = run_dataset_evaluation(
        s11_manifest,
        s11_gt,
        rendered_dir=vis_root / "stage11_holdout_accepted",
        render_accepted=True,
    )
    _enrich_source_crops(s11_eval, s11_gt, STAGE11_HOLDOUT_DIR / "source_crops")

    s9_audit = _audit_pages_for_tier(s9_manifest)
    s10_audit = _audit_pages_for_tier(s10_manifest)
    s11_audit = _audit_pages_for_tier(s11_manifest)

    payload = {
        "phase": "phase6_raw_runs",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "poc_frozen_at": "phase4",
        "stage9_frozen": {
            "evaluation": s9_eval,
            "page_wide_audit": s9_audit,
        },
        "stage10_previous_holdout": {
            "evaluation": s10_eval,
            "page_wide_audit": s10_audit,
        },
        "stage11_new_holdout": {
            "evaluation": s11_eval,
            "page_wide_audit": s11_audit,
        },
        "visual_review_disk_usage": _visual_disk_footprint_bytes(vis_root),
    }
    out_path = STAGE11_REPORT_DIR / "phase6_raw_runs.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


if __name__ == "__main__":
    data = run_phase6()
    compact: dict[str, Any] = {
        "visual_review_disk_usage": data["visual_review_disk_usage"],
        "tiers": {},
    }
    for tier_key in ("stage9_frozen", "stage10_previous_holdout", "stage11_new_holdout"):
        t = data[tier_key]
        ev = t["evaluation"]
        au = t["page_wide_audit"]
        compact["tiers"][tier_key] = {
            "summary": ev["summary"],
            "page_wide_totals": {
                "total_regions": au["total_regions"],
                "total_accepted_regions": au["total_accepted_regions"],
                "corrupted_accepted_count": au["corrupted_accepted_count"],
                "raw_bar_accepted_count": au["raw_bar_accepted_count"],
                "prose_label_leak_count": au["prose_label_leak_count"],
                "raw_total_extract_ms": round(sum(p["raw_extract_ms"] for p in au["pages"]), 3),
            },
            "items": [
                {
                    "item_id": it["item_id"],
                    "expected_outcome": it.get("expected_outcome"),
                    "primary_outcome": it["primary_outcome"],
                    "primary_uncertainty_reason": it["primary_uncertainty_reason"],
                    "primary_typst": it["primary_typst"],
                    "reference_typst": it["reference_typst"],
                    "corrupted_typst_detected": it["corrupted_typst_detected"],
                    "typst_compile_ok": it["typst_compile_ok"],
                    "rendered_png": it["rendered_png"],
                    "source_crop_path": it.get("source_crop_path"),
                }
                for it in ev["items"]
            ],
        }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
