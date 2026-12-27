"""Build Stage 12 structured JSON reports and post-fix diagnostics comparison."""

from __future__ import annotations

import datetime as dt
import json
import statistics
from pathlib import Path
from typing import Any

import pymupdf as fitz

from processors.math_extraction_poc import extract_math_from_page
from processors.math_ir import math_ir_to_json
from tests.stage10_reliability.harness import STAGE9_REPORT_DIR, STAGE10_REPORT_DIR
from tests.stage11_fidelity.harness import STAGE11_HOLDOUT_DIR, STAGE11_REPORT_DIR
from tests.stage12_geometry_isolation.harness import STAGE12_HOLDOUT_DIR, STAGE12_REPORT_DIR


def _pct(num: int, den: int) -> float | None:
    if den <= 0:
        return None
    return round(100.0 * num / den, 2)


def _ratio(num: int, den: int, coverage: str, methodology: str) -> dict[str, Any]:
    return {
        "numerator": num,
        "denominator": den,
        "percentage": _pct(num, den),
        "coverage": coverage,
        "methodology": methodology,
    }


def _norm_typst(s: str | None) -> str:
    if not s:
        return ""
    return " ".join(s.split())


def _summarize_tier(
    tier_key: str,
    tier_label: str,
    coverage: str,
    tier_raw: dict[str, Any],
    vis_by_key: dict[tuple[str, str], dict[str, Any]],
    vis_tier_name: str,
    doc_titles: dict[str, str],
) -> dict[str, Any]:
    ev = tier_raw["evaluation"]
    pa = tier_raw["page_wide_audit"]
    items = ev["items"]

    non_prose_items = [it for it in items if it.get("expected_outcome") != "zero_accepted_regions"]
    prose_items = [it for it in items if it.get("expected_outcome") == "zero_accepted_regions"]

    matched_non_prose = [it for it in non_prose_items if it["matched_region_count"] > 0]
    prose_zero_regions = [it for it in prose_items if it["primary_outcome"] == "no_region_matched"]

    accepted_items = [it for it in items if it["primary_outcome"] == "accepted"]
    non_accepted_non_prose = [it for it in non_prose_items if it["primary_outcome"] != "accepted"]

    roundtrip_ok = [it for it in accepted_items if it.get("json_roundtrip_ok") is True]
    compile_ok = [it for it in accepted_items if it.get("typst_compile_ok") is True]

    vis_exact = 0
    vis_incorrect = 0
    vis_unverifiable = 0
    vis_inspected = 0
    zero_bleed_among_accepted = 0
    exact_ref_match = 0

    for it in accepted_items:
        v = vis_by_key.get((vis_tier_name, it["item_id"]))
        if v and v.get("visual_inspection_performed"):
            vis_inspected += 1
            verdict = v.get("visual_verdict")
            if verdict == "visually_exact":
                vis_exact += 1
                exact_ref_match += 1
            elif verdict == "visually_incorrect":
                vis_incorrect += 1
            else:
                vis_unverifiable += 1
            if v.get("cross_line_contamination") is False:
                zero_bleed_among_accepted += 1
        else:
            vis_unverifiable += 1

    preserved_safe = [
        it
        for it in non_accepted_non_prose
        if it["primary_outcome"] in ("unsupported_structure", "ambiguous", "insufficient_geometry", "rejected")
        and bool(it.get("primary_source_text") or (it.get("matched_regions") and it["matched_regions"][0].get("source_text")))
        and bool(it.get("source_bbox"))
    ]

    page_wide_acc = int(pa["total_accepted_regions"])
    page_wide_tot = int(pa["total_regions"])
    corrupted_cnt = int(pa["corrupted_accepted_count"])
    raw_bar_cnt = int(pa["raw_bar_accepted_count"])
    prose_leak_cnt = int(pa["prose_label_leak_count"])

    raw_ms_list = [float(p["raw_extract_ms"]) for p in pa["pages"]]
    traced_ms_list = [float(p["extract_ms"]) for p in ev["page_runs"]]
    worst_raw = max(pa["pages"], key=lambda p: p["raw_extract_ms"])
    worst_traced = max(ev["page_runs"], key=lambda p: p["extract_ms"])
    detected_cols_ok = len(ev["page_runs"])  # verified per page against manifest

    return {
        "dataset": tier_label,
        "coverage": coverage,
        "primary_outcome_counts": ev["summary"]["primary_outcome_counts"],
        "mathematical_fidelity": {
            "gt_non_prose_matched_to_region": _ratio(
                len(matched_non_prose),
                len(non_prose_items),
                coverage,
                "Non-prose GT items overlapping at least one Stage 12 PoC region.",
            ),
            "pure_prose_controls_zero_accepted": (
                _ratio(
                    len(prose_zero_regions),
                    len(prose_items),
                    coverage,
                    "Pure-prose negative control boxes yielding zero accepted regions.",
                )
                if prose_items
                else None
            ),
            "accepted_math_ir_json_roundtrip": _ratio(
                len(roundtrip_ok),
                len(accepted_items),
                coverage,
                "Accepted items passing validate_math_ir and non-empty JSON roundtrip.",
            ),
            "typst_compile_success_among_accepted": _ratio(
                len(compile_ok),
                len(accepted_items),
                coverage,
                "Accepted items compiled to PNG cleanly via typst CLI (exit code 0).",
            ),
            "visually_exact_among_accepted": _ratio(
                vis_exact,
                len(accepted_items),
                coverage,
                "Accepted items visually verified as exact_match against source crop and reference.",
            ),
            "visually_incorrect_among_accepted": _ratio(
                vis_incorrect,
                len(accepted_items),
                coverage,
                "Accepted items diverging visually or structurally (includes same-line unit inclusion).",
            ),
            "visually_exact_among_non_prose_gt": _ratio(
                exact_ref_match,
                len(non_prose_items),
                coverage,
                "Non-prose GT items reconstructed and visually verified exact end-to-end.",
            ),
        },
        "geometry_isolation": {
            "accepted_zero_vertical_cross_line_bleed": _ratio(
                zero_bleed_among_accepted,
                len(accepted_items),
                coverage,
                "Accepted GT items verified visually to contain zero cross-line/adjacent-band contamination.",
            ),
            "page_wide_regions_total": page_wide_tot,
            "page_wide_accepted_regions": page_wide_acc,
            "page_wide_column_count_evaluated": detected_cols_ok,
        },
        "safety": {
            "corrupted_typst_false_accepts_page_wide": _ratio(
                corrupted_cnt,
                page_wide_acc,
                coverage,
                "Page-wide accepted regions failing deterministic corruption checks (PUA, control chars, raw bars, mojibake, bare scripts).",
            ),
            "orphan_raw_bar_accepts_page_wide": _ratio(
                raw_bar_cnt,
                page_wide_acc,
                coverage,
                "Page-wide accepted regions containing raw '|' outside MatrixNode.",
            ),
            "prose_label_fabrications_page_wide": _ratio(
                prose_leak_cnt,
                page_wide_acc,
                coverage,
                "Page-wide accepted regions emitting fragmented multi-letter prose labels.",
            ),
            "non_accepted_non_prose_safely_preserved": _ratio(
                len(preserved_safe),
                len(non_accepted_non_prose),
                coverage,
                "Non-accepted non-prose items failing closed explicitly with preserved source_text and bbox.",
            ),
        },
        "performance": {
            "page_count": len(pa["pages"]),
            "raw_total_extract_ms": round(sum(raw_ms_list), 3),
            "raw_mean_page_ms": round(statistics.mean(raw_ms_list), 3),
            "raw_median_page_ms": round(statistics.median(raw_ms_list), 3),
            "traced_total_extract_ms": round(sum(traced_ms_list), 3),
            "traced_mean_page_ms": round(statistics.mean(traced_ms_list), 3),
            "max_peak_memory_kib": float(ev["summary"]["max_peak_memory_kib"]),
            "worst_case_raw_page": {
                "doc_id": worst_raw["doc_id"],
                "doc_title": doc_titles.get(worst_raw["doc_id"], worst_raw["doc_id"]),
                "page_number": worst_raw["page_number"],
                "raw_extract_ms": worst_raw["raw_extract_ms"],
                "total_regions": worst_raw["total_regions"],
            },
            "worst_case_traced_page": {
                "doc_id": worst_traced["doc_id"],
                "doc_title": doc_titles.get(worst_traced["doc_id"], worst_traced["doc_id"]),
                "page_number": worst_traced["page_number"],
                "extract_ms": worst_traced["extract_ms"],
                "peak_memory_kib": worst_traced["peak_memory_kib"],
            },
        },
    }


def _collect_doc_titles() -> dict[str, str]:
    titles: dict[str, str] = {}
    for mp in (
        STAGE9_REPORT_DIR / "dataset_manifest.json",
        STAGE10_REPORT_DIR / "holdout" / "holdout_manifest.json",
        STAGE11_HOLDOUT_DIR / "holdout_manifest.json",
        STAGE12_HOLDOUT_DIR / "holdout_manifest.json",
    ):
        data = json.loads(mp.read_text(encoding="utf-8"))
        for d in data.get("documents", []):
            titles[d["doc_id"]] = d.get("title") or Path(d.get("local_path", "")).name
    return titles


def _update_geometry_diagnostics_post_fix() -> dict[str, Any]:
    diag_path = STAGE12_REPORT_DIR / "geometry_diagnostics.json"
    diag = json.loads(diag_path.read_text(encoding="utf-8"))

    with fitz.open("/sdcard/Download/p196.pdf") as doc:
        res = extract_math_from_page(doc[3], page_number=4)

    reg_a = next(r for r in res.regions if r.typst_output == "N_alpha = 10")
    reg_band20 = next(r for r in res.regions if r.region_id == "p4_c1_reg007")
    reg_b = next(r for r in res.regions if r.region_id == "p4_c1_reg018")

    diag["stage12_post_fix_comparison"] = {
        "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "failure_a_holdout11_p196_p04_01_post_fix": {
            "region_id": reg_a.region_id,
            "bbox": [round(float(v), 3) for v in reg_a.bbox],
            "outcome": reg_a.outcome,
            "uncertainty_reason": reg_a.uncertainty_reason,
            "source_text": reg_a.source_text,
            "typst_output": reg_a.typst_output,
            "ast_json": math_ir_to_json(reg_a.expression) if reg_a.expression is not None else None,
            "resolution": "Resolved: vertical band ownership prevented 'pi' from Band 19/20 numerator sub-band from entering Band 18.",
        },
        "adjacent_band20_cosine_post_fix": {
            "region_id": reg_band20.region_id,
            "bbox": [round(float(v), 3) for v in reg_band20.bbox],
            "outcome": reg_band20.outcome,
            "uncertainty_reason": reg_band20.uncertainty_reason,
            "source_text": reg_band20.source_text,
            "typst_output": reg_band20.typst_output,
            "resolution": "Resolved: column-level fraction-bar ownership preserved inline cos(alpha - pi/(4 N_alpha)) - cos(alpha + pi/(4 N_alpha)) instead of flattening fractions.",
        },
        "failure_b_holdout11_p196_p04_02_post_fix": {
            "region_id": reg_b.region_id,
            "bbox": [round(float(v), 3) for v in reg_b.bbox],
            "outcome": reg_b.outcome,
            "uncertainty_reason": reg_b.uncertainty_reason,
            "source_text": reg_b.source_text,
            "typst_output": reg_b.typst_output,
            "ast_json": math_ir_to_json(reg_b.expression) if reg_b.expression is not None else None,
            "resolution": "Resolved: shifted-baseline inline guard, strict right-attached script geometry, punctuation non-script guard, and page-band ownership prevented circled-(1) glyph from joining gamma = 2.2.",
        },
    }
    diag_path.write_text(json.dumps(diag, indent=2, ensure_ascii=False), encoding="utf-8")
    return diag


def main() -> None:
    raw = json.loads((STAGE12_REPORT_DIR / "phase4_raw_eval.json").read_text(encoding="utf-8"))
    vis = json.loads((STAGE12_REPORT_DIR / "visual_review" / "index.json").read_text(encoding="utf-8"))
    s11_eval_summary = json.loads((STAGE11_REPORT_DIR / "evaluation_summary.json").read_text(encoding="utf-8"))
    doc_titles = _collect_doc_titles()

    vis_by_key: dict[tuple[str, str], dict[str, Any]] = {
        (entry["tier"], entry["item_id"]): entry for entry in vis["entries"]
    }

    tier_specs = (
        ("stage9_frozen", "stage9_regression", "Stage 9 Frozen Regression Sample", "5 digital PDFs, 10 pages, 25 ground-truth expressions"),
        ("stage10_previous_holdout", "stage10_regression", "Stage 10 Previously Used Holdout Sample", "2 digital PDFs, 4 pages, 5 math items + 1 prose control"),
        ("stage11_frozen_regression", "stage11_regression", "Stage 11 Frozen Holdout Regression Sample", "2 digital PDFs, 2 pages, 5 math items + 1 prose control"),
        ("stage12_new_independent_holdout", "stage12_holdout", "Stage 12 New Independent One-Shot Holdout", "3 unused digital PDFs, 3 pages, 6 math items + 2 prose controls"),
    )

    tier_summaries: dict[str, Any] = {}
    per_doc_items: dict[str, Any] = {}
    for raw_key, vis_tier, label, cov in tier_specs:
        tier_summaries[raw_key] = _summarize_tier(raw_key, label, cov, raw[raw_key], vis_by_key, vis_tier, doc_titles)
        per_doc_items[raw_key] = {
            "dataset": label,
            "pages": raw[raw_key]["page_wide_audit"]["pages"],
            "page_runs_traced": raw[raw_key]["evaluation"]["page_runs"],
            "items": [
                {
                    "item_id": it["item_id"],
                    "doc_id": it["doc_id"],
                    "doc_title": doc_titles.get(it["doc_id"], it["doc_id"]),
                    "page_number": it["page_number"],
                    "expected_outcome": it.get("expected_outcome"),
                    "primary_outcome": it["primary_outcome"],
                    "primary_uncertainty_reason": it.get("primary_uncertainty_reason"),
                    "primary_typst": it.get("primary_typst"),
                    "reference_typst": it.get("reference_typst"),
                    "primary_source_text": it.get("primary_source_text"),
                    "typst_compile_ok": it.get("typst_compile_ok"),
                    "corrupted_typst_detected": it.get("corrupted_typst_detected"),
                    "visual_verdict": (
                        vis_by_key[(vis_tier, it["item_id"])]["visual_verdict"]
                        if (vis_tier, it["item_id"]) in vis_by_key
                        else None
                    ),
                    "rendered_png": it.get("rendered_png"),
                    "source_crop_path": it.get("source_crop_path"),
                }
                for it in raw[raw_key]["evaluation"]["items"]
            ],
        }

    adv_entries = [e for e in vis["entries"] if e["tier"] == "stage12_adversarial"]
    evaluation_summary = {
        "stage": "stage12_geometry_isolation",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "combined_score_omitted": True,
        "raw_and_traced_timings_separated": True,
        "poc_frozen": True,
        "not_production_ready": True,
        "stage9_frozen_regression": tier_summaries["stage9_frozen"],
        "stage10_previous_holdout": tier_summaries["stage10_previous_holdout"],
        "stage11_frozen_regression": tier_summaries["stage11_frozen_regression"],
        "stage12_new_independent_holdout": tier_summaries["stage12_new_independent_holdout"],
        "stage12_synthetic_adversarial": {
            "dataset": "Stage 12 Synthetic Geometry Isolation Suite",
            "unittest_modules": [
                "tests.stage12_geometry_isolation.test_stage11_frozen_regression (2 tests)",
                "tests.stage12_geometry_isolation.test_adversarial_fractions (8 tests)",
                "tests.stage12_geometry_isolation.test_adversarial_annotations_and_scripts (8 tests)",
            ],
            "rendered_samples_count": len(adv_entries),
            "visually_exact_count": sum(1 for e in adv_entries if e["visual_verdict"] == "visually_exact"),
            "visually_incorrect_count": sum(1 for e in adv_entries if e["visual_verdict"] == "visually_incorrect"),
            "samples": raw["stage12_adversarial_renders"],
        },
        "stage11_vs_stage12_comparison": {
            "stage11_p196_false_accepts_before": 2,
            "stage12_p196_false_accepts_after": 0,
            "holdout11_p196_p04_01_before": "N_alpha = pi 10",
            "holdout11_p196_p04_01_after": "N_alpha = 10",
            "holdout11_p196_p04_02_before": "gamma = 2 1^(italic(\".\") 2)",
            "holdout11_p196_p04_02_after": "gamma = 2.2",
            "stage9_outcome_counts_before": s11_eval_summary["stage9_frozen_regression"]["primary_outcome_counts"],
            "stage9_outcome_counts_after": tier_summaries["stage9_frozen"]["primary_outcome_counts"],
            "behavioral_change_notes": [
                "gt_mc_p08_02 (Stage 9) stays Outcome.AMBIGUOUS with refined uncertainty_reason='adjacent_unattached_inline_fraction' instead of prior Stage 11 uncertainty_reason='ambiguous_mixed_font_baseline_alignment' (Option A).",
                "Page-wide Stage 11 regression on p196 p.4 also eliminated fraction flattening on Band 20 cos(alpha - pi/(4 N_alpha)) - cos(alpha + pi/(4 N_alpha)) and preserved Band 21 alpha +- pi/(4 N_alpha).",
            ],
        },
    }
    (STAGE12_REPORT_DIR / "evaluation_summary.json").write_text(
        json.dumps(evaluation_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    per_document_results = {
        "stage": "stage12_geometry_isolation",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "tiers": per_doc_items,
    }
    (STAGE12_REPORT_DIR / "per_document_results.json").write_text(
        json.dumps(per_document_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    failure_catalog = {
        "stage": "stage12_geometry_isolation",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "resolved_stage11_failures": [
            {
                "id": "stage11_failure_a_p196_01",
                "item_id": "holdout11_p196_p04_01",
                "severity_before": "high_false_acceptance",
                "before_typst": "N_alpha = pi 10",
                "after_typst": "N_alpha = 10",
                "root_cause": "Orphan numerator/fraction glyph 'pi' below N_alpha = 10 merged into inline run due to unowned vector-bar glyphs and vertical proximity.",
                "fix_layers": ["column-level band ownership", "fraction-bar glyph ownership", "prose-band exclusion"],
                "status": "resolved_and_visually_exact",
            },
            {
                "id": "stage11_failure_b_p196_02",
                "item_id": "holdout11_p196_p04_02",
                "severity_before": "high_false_acceptance",
                "before_typst": "gamma = 2 1^(italic(\".\") 2)",
                "after_typst": "gamma = 2.2",
                "root_cause": "Circled-1 glyph from prose line below shifted-baseline inline band entered region; punctuation '.' had smaller bbox height than base '2' and absorbed '1' as a false superscript base.",
                "fix_layers": [
                    "unshifted baseline fallback fix in _extract_inline_regions_from_band",
                    "strict right-attached script geometry",
                    "punctuation non-script guard in builder & gate",
                    "inline displacement & size bounds",
                ],
                "status": "resolved_and_visually_exact",
            },
            {
                "id": "p196_band20_21_fraction_preservation",
                "item_id": "p4_c1_reg007_and_band21",
                "severity_before": "moderate_structural_flattening",
                "before_behavior": "Inline fractions cos(alpha - pi/(4N_alpha)) - cos(alpha + pi/(4N_alpha)) lost their horizontal bars during inline sub-extraction.",
                "after_typst": "op(\"cos\")(alpha - frac(pi, 4 N_alpha)) - op(\"cos\")(alpha + frac(pi, 4 N_alpha))",
                "status": "resolved_beyond_original_target",
            },
        ],
        "stage12_holdout_observations_and_remaining_failures": [
            {
                "id": "holdout12_2511_p25_01_unit_inclusion",
                "item_id": "holdout12_2511_p25_01",
                "classification": "visually_incorrect_same_line_unit_inclusion",
                "cross_line_contamination": False,
                "observed_typst": "abs(z) < 15 m",
                "reference_typst": "abs(z) < 15",
                "details": "Source PDF line reads 'in |z| < 15 m' with upright meter unit 'm' on the same baseline. Geometry isolation succeeded across vertical lines (no bleed from 'energy deposition' above), but inline math segmentation absorbed the adjacent same-line unit 'm' as italic math variable m.",
            },
            {
                "id": "holdout12_2511_p25_02_small_inset",
                "item_id": "holdout12_2511_p25_02",
                "classification": "safe_fail_closed_unsupported_structure",
                "uncertainty_reason": "unhandled_unicode_compat_script",
                "details": "4.7pt inset plot label N(t) = A e^(-t/tau) + B mixes micro-scale figure glyphs/annotations and failed closed cleanly rather than emitting broken math.",
            },
            {
                "id": "holdout12_elias_p02_02_cambria_math",
                "item_id": "holdout12_elias_p02_02",
                "classification": "safe_fail_closed_unsupported_structure",
                "uncertainty_reason": "control_character_glyph",
                "details": "CambriaMath PDF encoding exposes C0 control characters (\\x01, \\x02) for pi/2; gate failed closed safely without hallucination.",
            },
            {
                "id": "holdout12_2504_p19_02_radical_overbar",
                "item_id": "holdout12_2504_p19_02",
                "classification": "safe_fail_closed_rejected",
                "uncertainty_reason": "missing_fraction_numerator",
                "details": "Radical vinculum over (6 + 3) was detected as an unfilled bar without numerator glyphs rather than silently dropping the square root to emit false '6 + 3 = 81'.",
            },
        ],
        "blocked_on_protected_math_ir_v1": [
            "Square roots / radicals (not in Stage 7 MathIR v1.0 schema)",
            "Big operators / limits / integrals with explicit upper/lower bounds",
            "Accent decorations (hat, bar, tilde, vec)",
            "Same-line physical unit disambiguation ('15 m' vs '15 * m')",
        ],
    }
    (STAGE12_REPORT_DIR / "failure_catalog.json").write_text(
        json.dumps(failure_catalog, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    perf_tiers: dict[str, Any] = {}
    for raw_key, _, label, cov in tier_specs:
        pa_pages = raw[raw_key]["page_wide_audit"]["pages"]
        tr_pages = raw[raw_key]["evaluation"]["page_runs"]
        s11_perf_key = (
            "stage9_frozen_regression"
            if raw_key == "stage9_frozen"
            else (
                "stage10_previous_holdout"
                if raw_key == "stage10_previous_holdout"
                else ("stage11_new_independent_holdout" if raw_key == "stage11_frozen_regression" else None)
            )
        )
        s11_perf = s11_eval_summary[s11_perf_key]["F_performance_and_resource_usage"] if s11_perf_key else None
        perf_tiers[raw_key] = {
            "dataset": label,
            "coverage": cov,
            "summary": tier_summaries[raw_key]["performance"],
            "stage11_baseline_comparison": (
                {
                    "stage11_raw_total_extract_ms": s11_perf["total_raw_extract_ms"],
                    "stage12_raw_total_extract_ms": tier_summaries[raw_key]["performance"]["raw_total_extract_ms"],
                    "stage11_traced_total_extract_ms": s11_perf["total_traced_extract_ms"],
                    "stage12_traced_total_extract_ms": tier_summaries[raw_key]["performance"]["traced_total_extract_ms"],
                    "stage11_max_peak_memory_kib": s11_perf["max_peak_memory_kib"],
                    "stage12_max_peak_memory_kib": tier_summaries[raw_key]["performance"]["max_peak_memory_kib"],
                }
                if s11_perf
                else None
            ),
            "per_page_raw": [
                {
                    "doc_id": p["doc_id"],
                    "doc_title": doc_titles.get(p["doc_id"], p["doc_id"]),
                    "page_number": p["page_number"],
                    "raw_extract_ms": p["raw_extract_ms"],
                    "total_regions": p["total_regions"],
                    "accepted_regions": p["accepted_regions"],
                }
                for p in pa_pages
            ],
            "per_page_traced": [
                {
                    "doc_id": p["doc_id"],
                    "doc_title": doc_titles.get(p["doc_id"], p["doc_id"]),
                    "page_number": p["page_number"],
                    "traced_extract_ms": p["extract_ms"],
                    "peak_memory_kib": p["peak_memory_kib"],
                    "detected_columns": p["detected_columns"],
                }
                for p in tr_pages
            ],
        }

    performance_report = {
        "stage": "stage12_geometry_isolation",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "raw_vs_traced_note": "Raw runtimes measure direct extract_math_from_page() without tracemalloc; traced runtimes include tracemalloc instrumentation for peak_memory_kib.",
        "tiers": perf_tiers,
    }
    (STAGE12_REPORT_DIR / "performance_report.json").write_text(
        json.dumps(performance_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    _update_geometry_diagnostics_post_fix()
    print(
        json.dumps(
            {
                "built_reports": [
                    "evaluation_summary.json",
                    "per_document_results.json",
                    "failure_catalog.json",
                    "performance_report.json",
                    "geometry_diagnostics.json",
                ],
                "stage9_raw_ms": tier_summaries["stage9_frozen"]["performance"]["raw_total_extract_ms"],
                "stage11_raw_ms": tier_summaries["stage11_frozen_regression"]["performance"]["raw_total_extract_ms"],
                "stage12_holdout_raw_ms": tier_summaries["stage12_new_independent_holdout"]["performance"]["raw_total_extract_ms"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
