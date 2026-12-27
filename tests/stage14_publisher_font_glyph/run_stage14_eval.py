"""Stage 14 Phase 4 one-shot evaluation runner across frozen Stage 9-13 baselines + Stage 14 independent holdout."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from processors.math_extraction_poc import DecisionOutcome
from tests.stage10_reliability.harness import (
    STAGE9_REPORT_DIR,
    STAGE10_REPORT_DIR,
    run_dataset_evaluation,
)
from tests.stage11_fidelity.harness import STAGE11_HOLDOUT_DIR
from tests.stage11_fidelity.run_phase6_eval import _audit_pages_for_tier, _enrich_source_crops
from tests.stage12_geometry_isolation.harness import STAGE12_HOLDOUT_DIR
from tests.stage13_semantic_boundary.harness import STAGE13_HOLDOUT_DIR, STAGE13_REPORT_DIR
from tests.stage13_semantic_boundary.run_stage13_eval import _render_adversarial_samples
from tests.stage14_publisher_font_glyph.harness import (
    STAGE14_HOLDOUT_DIR,
    STAGE14_REPORT_DIR,
    write_json_exclusive,
)


def _summarize_tier(tier_key: str, ev: dict[str, Any], pa: dict[str, Any]) -> dict[str, Any]:
    return {
        "summary": ev["summary"],
        "raw_extract_ms": round(sum(p["raw_extract_ms"] for p in pa["pages"]), 3),
        "traced_extract_ms": round(sum(p["extract_ms"] for p in ev.get("page_runs", [])), 3),
        "peak_memory_kib": max((p["peak_memory_kib"] for p in ev.get("page_runs", [])), default=0.0),
        "page_wide_accepted": pa["total_accepted_regions"],
        "page_wide_total": pa["total_regions"],
        "corrupted": pa["corrupted_accepted_count"],
        "raw_bars": pa["raw_bar_accepted_count"],
        "prose_leaks": pa["prose_label_leak_count"],
        "page_wide_sample_warnings": pa.get("sample_warnings", [])[:20],
    }


def _enrich_stage14_metadata(ev: dict[str, Any], gt_path: Path) -> None:
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    by_id = {it["item_id"]: it for it in gt.get("items", [])}
    for it in ev.get("items", []):
        g = by_id.get(it["item_id"], {})
        for field in (
            "tier",
            "pattern_group",
            "target_category",
            "expected_outcome",
            "reason_for_inclusion",
            "adjacent_prose",
            "math_core_bbox",
            "source_crop_path",
        ):
            if field in g:
                it[field] = g[field]


def main() -> None:
    out_json = STAGE14_REPORT_DIR / "phase4_raw_eval.json"
    if out_json.exists():
        raise FileExistsError(f"Refusing to overwrite existing {out_json}")

    vis_root = STAGE14_REPORT_DIR / "visual_review"
    tier_configs = (
        ("stage9_frozen", "stage9_regression", STAGE9_REPORT_DIR / "dataset_manifest.json", STAGE9_REPORT_DIR / "ground_truth.json", STAGE9_REPORT_DIR / "source_crops"),
        ("stage10_previous_holdout", "stage10_regression", STAGE10_REPORT_DIR / "holdout" / "holdout_manifest.json", STAGE10_REPORT_DIR / "holdout" / "holdout_ground_truth.json", STAGE10_REPORT_DIR / "holdout" / "source_crops"),
        ("stage11_frozen_regression", "stage11_regression", STAGE11_HOLDOUT_DIR / "holdout_manifest.json", STAGE11_HOLDOUT_DIR / "holdout_ground_truth.json", STAGE11_HOLDOUT_DIR / "source_crops"),
        ("stage12_frozen_regression", "stage12_regression", STAGE12_HOLDOUT_DIR / "holdout_manifest.json", STAGE12_HOLDOUT_DIR / "holdout_ground_truth.json", STAGE12_HOLDOUT_DIR / "source_crops"),
        ("stage13_frozen_holdout", "stage13_holdout", STAGE13_HOLDOUT_DIR / "holdout_manifest.json", STAGE13_HOLDOUT_DIR / "holdout_ground_truth.json", STAGE13_HOLDOUT_DIR / "source_crops"),
        ("stage14_independent_holdout", "stage14_holdout", STAGE14_HOLDOUT_DIR / "holdout_manifest.json", STAGE14_HOLDOUT_DIR / "holdout_ground_truth.json", STAGE14_HOLDOUT_DIR / "source_crops"),
    )

    payload: dict[str, Any] = {
        "phase": "stage14_phase4_raw_eval",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    for raw_key, vis_dir, m_path, gt_path, crop_dir in tier_configs:
        ev = run_dataset_evaluation(m_path, gt_path, rendered_dir=vis_root / vis_dir, render_accepted=True)
        _enrich_source_crops(ev, gt_path, crop_dir)
        if raw_key == "stage14_independent_holdout":
            _enrich_stage14_metadata(ev, gt_path)
        pa = _audit_pages_for_tier(m_path)
        payload[raw_key] = {"evaluation": ev, "page_wide_audit": pa}

    payload["stage13_adversarial_renders"] = _render_adversarial_samples(vis_root / "stage13_adversarial")

    # Compare frozen Stage 9-13 items against Stage 13's recorded phase4_raw_eval.json
    s13_eval_path = STAGE13_REPORT_DIR / "phase4_raw_eval.json"
    s13_raw = json.loads(s13_eval_path.read_text(encoding="utf-8"))
    s13_tier_key_map = {
        "stage9_frozen": "stage9_frozen",
        "stage10_previous_holdout": "stage10_previous_holdout",
        "stage11_frozen_regression": "stage11_frozen_regression",
        "stage12_frozen_regression": "stage12_frozen_regression",
        "stage13_frozen_holdout": "stage13_new_independent_holdout",
    }
    deltas: list[dict[str, Any]] = []
    for s14_key, s13_key in s13_tier_key_map.items():
        prev_items = {it["item_id"]: it for it in s13_raw[s13_key]["evaluation"]["items"]}
        for cur_it in payload[s14_key]["evaluation"]["items"]:
            iid = cur_it["item_id"]
            prv = prev_items.get(iid, {})
            if prv.get("primary_outcome") != cur_it["primary_outcome"] or prv.get("primary_typst") != cur_it["primary_typst"]:
                deltas.append(
                    {
                        "tier": s14_key,
                        "item_id": iid,
                        "stage13_outcome": prv.get("primary_outcome"),
                        "stage14_outcome": cur_it["primary_outcome"],
                        "stage13_typst": prv.get("primary_typst"),
                        "stage14_typst": cur_it["primary_typst"],
                        "rendered_png": cur_it.get("rendered_png"),
                        "source_crop_path": cur_it.get("source_crop_path"),
                    }
                )
    payload["frozen_tier_deltas_vs_stage13"] = deltas

    # Explicit Stage 14 page-wide safety checks on accepted regions
    safety_audit: dict[str, Any] = {}
    for s14_key, _, _, _, _ in tier_configs:
        pa = payload[s14_key]["page_wide_audit"]
        accepted_pages = pa.get("pages", [])
        safety_audit[s14_key] = {
            "page_count": len(accepted_pages),
            "total_regions": pa["total_regions"],
            "total_accepted_regions": pa["total_accepted_regions"],
            "corrupted_accepted_count": pa["corrupted_accepted_count"],
            "raw_bar_accepted_count": pa["raw_bar_accepted_count"],
            "prose_label_leak_count": pa["prose_label_leak_count"],
        }
    payload["page_wide_safety_summary"] = safety_audit

    write_json_exclusive(out_json, payload)

    compact = {
        "tiers": {rk: _summarize_tier(rk, payload[rk]["evaluation"], payload[rk]["page_wide_audit"]) for rk, *_ in tier_configs},
        "frozen_tier_deltas_vs_stage13": deltas,
        "stage14_holdout_items": [
            {
                "item_id": it["item_id"],
                "pattern_group": it.get("pattern_group"),
                "expected_outcome": it.get("expected_outcome"),
                "ref": it.get("reference_typst"),
                "outcome": it["primary_outcome"],
                "reason": it.get("primary_uncertainty_reason"),
                "typst": it.get("primary_typst"),
                "png": it.get("rendered_png"),
            }
            for it in payload["stage14_independent_holdout"]["evaluation"]["items"]
        ],
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
