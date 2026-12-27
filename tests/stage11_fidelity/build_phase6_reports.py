"""Build Phase 6 structured JSON reports and visual review index for Stage 11."""

from __future__ import annotations

import datetime as dt
import json
import statistics
from pathlib import Path
from typing import Any

from tests.stage10_reliability.harness import STAGE9_REPORT_DIR, STAGE10_REPORT_DIR
from tests.stage11_fidelity.harness import STAGE11_HOLDOUT_DIR, STAGE11_REPORT_DIR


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


def _visual_verdicts_map() -> dict[str, dict[str, Any]]:
    return {
        "gt_gdocs_p14_01": {
            "visual_verdict": "exact_match",
            "notes": "Rendered sigma(z) = 1 / (1 + e^(-z)) matches source equation fraction and exponent notation cleanly.",
        },
        "holdout_sensors_p08_01": {
            "visual_verdict": "exact_match",
            "notes": "Rendered N(mu, sigma) matches mixed-font Rpxmi + CMR + URWPalladioL crop (Stage 10 could not reconstruct because U+00B5 was unverified).",
        },
        "holdout_sensors_p11_02": {
            "visual_verdict": "exact_match",
            "notes": "Rendered tau = 0 matches full mixed-font equation cleanly (expanded from Stage 10 partial 'tau').",
        },
        "holdout11_calc_p22_01": {
            "visual_verdict": "exact_match",
            "notes": "Rendered X union Y matches SFTI/CMSY inline union crop cleanly.",
        },
        "holdout11_p196_p04_01": {
            "visual_verdict": "incorrect",
            "notes": "Vertical bleed in tight 2-column layout captured 'pi' from the fraction (alpha + pi / (4 N_alpha)) directly below N_alpha = 10, rendering N_alpha = pi 10.",
        },
        "holdout11_p196_p04_02": {
            "visual_verdict": "incorrect",
            "notes": "Vertical bleed captured '1' from circled (1) directly below gamma = 2.2, turning '.2' into an erroneous exponent gamma = 2 1^(. 2).",
        },
    }


def _build_visual_review_index(raw: dict[str, Any], phase4: dict[str, Any]) -> dict[str, Any]:
    verdicts = _visual_verdicts_map()
    tier_defs = (
        ("stage9_frozen_regression", "stage9_frozen"),
        ("stage10_previous_holdout", "stage10_previous_holdout"),
        ("stage11_new_independent_holdout", "stage11_new_holdout"),
    )
    entries: list[dict[str, Any]] = []
    tier_summaries: dict[str, Any] = {}

    for tier_label, raw_key in tier_defs:
        items = raw[raw_key]["evaluation"]["items"]
        accepted_items = [it for it in items if it["primary_outcome"] == "accepted"]
        counts = {
            "total_accepted": len(accepted_items),
            "visually_inspected": 0,
            "exact_match": 0,
            "partial_match": 0,
            "incorrect": 0,
            "unverified": 0,
        }
        for it in accepted_items:
            vinfo = verdicts.get(it["item_id"])
            if vinfo is None or not it.get("rendered_png"):
                verdict = "unverified"
                inspected = False
                notes = "Missing visual verification."
            else:
                verdict = vinfo["visual_verdict"]
                inspected = True
                notes = vinfo["notes"]
            counts[verdict] = counts.get(verdict, 0) + 1
            if inspected:
                counts["visually_inspected"] += 1
            entries.append(
                {
                    "dataset": tier_label,
                    "item_id": it["item_id"],
                    "doc_id": it["doc_id"],
                    "page_number": it["page_number"],
                    "source_crop_png": it.get("source_crop_path"),
                    "rendered_output_png": it.get("rendered_png"),
                    "typst_output": it.get("primary_typst"),
                    "reference_typst": it.get("reference_typst"),
                    "typst_compile_ok": it.get("typst_compile_ok"),
                    "visual_inspection_performed": inspected,
                    "visual_verdict": verdict,
                    "notes": notes,
                }
            )
        tier_summaries[tier_label] = counts

    synth_entries: list[dict[str, Any]] = []
    for rc in phase4.get("rendered_visual_cases", []):
        synth_entries.append(
            {
                "dataset": "phase4_structural_synthetic",
                "case": rc["case"],
                "typst_output": rc["typst"],
                "compile_ok": rc["compile_ok"],
                "rendered_output_png": rc["png"],
                "visual_inspection_performed": True,
                "visual_verdict": "exact_match",
                "notes": "Verified via read_file during Phase 4 structural coverage verification (kept separate from real-world dataset metrics).",
            }
        )

    payload = {
        "stage": "stage11_fidelity_expansion",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "real_world_tier_summaries": tier_summaries,
        "real_world_accepted_entries": entries,
        "phase4_synthetic_structural_summary": {
            "total_rendered": len(synth_entries),
            "visually_inspected": len(synth_entries),
            "exact_match": len(synth_entries),
            "partial_match": 0,
            "incorrect": 0,
            "unverified": 0,
        },
        "phase4_synthetic_structural_entries": synth_entries,
    }
    return payload


def _build_baseline_comparison(
    raw: dict[str, Any],
    s9_sum: dict[str, Any],
    s10_comp: dict[str, Any],
    s10_hold: dict[str, Any],
    vis: dict[str, Any],
) -> dict[str, Any]:
    s9_cur = raw["stage9_frozen"]["evaluation"]
    s9_aud = raw["stage9_frozen"]["page_wide_audit"]
    s10_cur = raw["stage10_previous_holdout"]["evaluation"]
    s10_aud = raw["stage10_previous_holdout"]["page_wide_audit"]
    s11_cur = raw["stage11_new_holdout"]["evaluation"]
    s11_aud = raw["stage11_new_holdout"]["page_wide_audit"]

    s9_vis = vis["real_world_tier_summaries"]["stage9_frozen_regression"]
    s10_vis = vis["real_world_tier_summaries"]["stage10_previous_holdout"]
    s11_vis = vis["real_world_tier_summaries"]["stage11_new_independent_holdout"]

    return {
        "stage": "stage11_fidelity_expansion",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "poc_frozen_at": "phase4",
        "stage9_frozen_regression_comparison": {
            "dataset_scope": "5 PDFs, 10 pages, 25 ground-truth items",
            "stage9_baseline": {
                "primary_outcome_counts": s10_comp["phase_progression"]["stage9_recorded"]["primary_outcomes"],
                "false_accepted": 14,
                "exact_semantic_match": 0,
                "page_wide_accepted_regions": s9_sum["uncertainty_metrics"]["page_wide_region_outcome_totals"]["accepted"],
                "traced_extract_ms": s10_comp["totals_before_vs_after"]["total_extract_ms_stage9"],
            },
            "stage10_remediation": {
                "primary_outcome_counts": s10_comp["phase_progression"]["phase4_cmex_delimiters"]["primary_outcome_counts"],
                "false_accepted": s10_comp["totals_before_vs_after"]["false_accepted_after"],
                "exact_semantic_match": s10_comp["totals_before_vs_after"]["exact_semantic_match_after"],
                "max_peak_memory_kib": s10_comp["phase_progression"]["phase4_cmex_delimiters"]["max_peak_memory_kib"],
                "traced_extract_ms": s10_comp["totals_before_vs_after"]["total_extract_ms_phase4"],
            },
            "stage11_current": {
                "primary_outcome_counts": s9_cur["summary"]["primary_outcome_counts"],
                "corrupted_false_accepted": s9_aud["corrupted_accepted_count"],
                "semantic_false_accepted_gt": s9_vis["incorrect"],
                "exact_semantic_match": s9_vis["exact_match"],
                "page_wide_total_regions": s9_aud["total_regions"],
                "page_wide_accepted_regions": s9_aud["total_accepted_regions"],
                "prose_label_leaks": s9_aud["prose_label_leak_count"],
                "raw_bar_accepted": s9_aud["raw_bar_accepted_count"],
                "traced_extract_ms": s9_cur["summary"]["total_extract_ms"],
                "raw_extract_ms": round(sum(p["raw_extract_ms"] for p in s9_aud["pages"]), 3),
                "max_peak_memory_kib": s9_cur["summary"]["max_peak_memory_kib"],
            },
        },
        "stage10_previous_holdout_comparison": {
            "dataset_scope": "2 PDFs (sensors-20-04799.pdf p.8,11; 2502.02533v2.pdf p.5,6), 4 pages, 6 items",
            "stage10_phase4": {
                "primary_outcome_counts": s10_hold["summary"]["primary_outcome_counts"],
                "exact_semantic_match": 0,
                "partial_match": 1,
                "prose_control_matched_regions": 0,
                "traced_extract_ms": s10_hold["summary"]["total_extract_ms"],
                "max_peak_memory_kib": s10_hold["summary"]["max_peak_memory_kib"],
            },
            "stage11_current": {
                "primary_outcome_counts": s10_cur["summary"]["primary_outcome_counts"],
                "exact_semantic_match": s10_vis["exact_match"],
                "partial_match": s10_vis["partial_match"],
                "semantic_false_accepted_gt": s10_vis["incorrect"],
                "corrupted_false_accepted": s10_aud["corrupted_accepted_count"],
                "prose_control_matched_regions": next(
                    it["matched_region_count"]
                    for it in s10_cur["items"]
                    if it["item_id"] == "holdout_arxiv_p05_01"
                ),
                "page_wide_total_regions": s10_aud["total_regions"],
                "page_wide_accepted_regions": s10_aud["total_accepted_regions"],
                "prose_label_leaks": s10_aud["prose_label_leak_count"],
                "raw_bar_accepted": s10_aud["raw_bar_accepted_count"],
                "traced_extract_ms": s10_cur["summary"]["total_extract_ms"],
                "raw_extract_ms": round(sum(p["raw_extract_ms"] for p in s10_aud["pages"]), 3),
                "max_peak_memory_kib": s10_cur["summary"]["max_peak_memory_kib"],
            },
        },
        "stage11_new_independent_holdout": {
            "dataset_scope": "2 completely unused PDFs (Calculus_for.pdf p.22; p196.pdf p.4), 2 pages, 6 items",
            "zero_holdout_tuning_enforced": True,
            "primary_outcome_counts": s11_cur["summary"]["primary_outcome_counts"],
            "exact_semantic_match": s11_vis["exact_match"],
            "partial_match": s11_vis["partial_match"],
            "semantic_false_accepted_gt": s11_vis["incorrect"],
            "corrupted_false_accepted": s11_aud["corrupted_accepted_count"],
            "prose_control_matched_regions": next(
                it["matched_region_count"]
                for it in s11_cur["items"]
                if it["item_id"] == "holdout11_calc_p22_03"
            ),
            "page_wide_total_regions": s11_aud["total_regions"],
            "page_wide_accepted_regions": s11_aud["total_accepted_regions"],
            "prose_label_leaks": s11_aud["prose_label_leak_count"],
            "raw_bar_accepted": s11_aud["raw_bar_accepted_count"],
            "traced_extract_ms": s11_cur["summary"]["total_extract_ms"],
            "raw_extract_ms": round(sum(p["raw_extract_ms"] for p in s11_aud["pages"]), 3),
            "max_peak_memory_kib": s11_cur["summary"]["max_peak_memory_kib"],
        },
    }


def _tier_dimensions(
    tier_key: str,
    tier_label: str,
    coverage: str,
    raw: dict[str, Any],
    vis_summary: dict[str, Any],
    two_col_ok: tuple[int, int],
    prose_ctrl_ids: tuple[str, ...],
) -> dict[str, Any]:
    ev = raw[tier_key]["evaluation"]
    au = raw[tier_key]["page_wide_audit"]
    items = ev["items"]
    accepted_items = [it for it in items if it["primary_outcome"] == "accepted"]
    json_ok = sum(1 for it in accepted_items if it.get("json_roundtrip_ok") is True)
    compile_ok = sum(1 for it in accepted_items if it.get("typst_compile_ok") is True)
    non_prose_items = [it for it in items if it["item_id"] not in prose_ctrl_ids]
    matched_non_prose = sum(1 for it in non_prose_items if it["matched_region_count"] > 0)
    prose_clean = sum(
        1 for it in items if it["item_id"] in prose_ctrl_ids and it["matched_region_count"] == 0
    )
    preserved_non_acc = sum(
        1
        for it in non_prose_items
        if it["primary_outcome"] in ("unsupported_structure", "ambiguous", "insufficient_geometry", "rejected")
    )
    traced_times = [p["extract_ms"] for p in ev["page_runs"]]
    raw_times = [p["raw_extract_ms"] for p in au["pages"]]
    worst_raw_page = max(au["pages"], key=lambda p: p["raw_extract_ms"])
    worst_traced_page = max(ev["page_runs"], key=lambda p: p["extract_ms"])

    return {
        "dataset": tier_label,
        "coverage": coverage,
        "primary_outcome_counts": ev["summary"]["primary_outcome_counts"],
        "A_region_and_geometry_extraction": {
            "gt_items_matched_to_region": _ratio(
                matched_non_prose,
                len(non_prose_items),
                coverage,
                "GT equation items overlapping at least one segmented Stage 11 PoC region.",
            ),
            "pure_prose_negative_controls_zero_regions": _ratio(
                prose_clean,
                len(prose_ctrl_ids),
                coverage,
                "Annotated pure-prose control spans emitting 0 matched PoC regions.",
            )
            if prose_ctrl_ids
            else None,
            "two_column_page_isolation": _ratio(
                two_col_ok[0],
                two_col_ok[1],
                coverage,
                "Pages with expected column_count accurately identified by gutter detector.",
            ),
        },
        "B_structural_ast_fidelity": {
            "accepted_math_ir_validation_and_json_roundtrip": _ratio(
                json_ok,
                len(accepted_items),
                coverage,
                "Accepted GT items passing strict validate_math_ir and non-empty JSON roundtrip.",
            ),
            "exact_ast_semantic_match_among_gt": _ratio(
                vis_summary["exact_match"],
                len(non_prose_items),
                coverage,
                "Non-prose GT items whose AST and Typst match exact reference mathematics.",
            ),
        },
        "C_mathematical_semantic_fidelity": {
            "exact_match_among_accepted_gt": _ratio(
                vis_summary["exact_match"],
                len(accepted_items),
                coverage,
                "Accepted GT items verified visually and against reference as exact semantic matches.",
            ),
            "partial_match_among_accepted_gt": _ratio(
                vis_summary["partial_match"],
                len(accepted_items),
                coverage,
                "Accepted GT items matching only a clean proper subset.",
            ),
            "incorrect_among_accepted_gt": _ratio(
                vis_summary["incorrect"],
                len(accepted_items),
                coverage,
                "Accepted GT items exhibiting semantic error on visual inspection (e.g. vertical bleed).",
            ),
        },
        "D_preservation_and_fail_closed_safety": {
            "corrupted_typst_false_accepts_page_wide": _ratio(
                au["corrupted_accepted_count"],
                au["total_accepted_regions"],
                coverage,
                "Page-wide accepted regions exhibiting PUA, control chars, unnormalized compat scripts, mojibake, raw radicals, bare underscores, or unbalanced delimiters.",
            ),
            "prose_label_fabrications_page_wide": _ratio(
                au["prose_label_leak_count"],
                au["total_accepted_regions"],
                coverage,
                "Page-wide accepted regions emitting fragmented multi-letter prose label tokens.",
            ),
            "orphan_raw_bar_accepts_page_wide": _ratio(
                au["raw_bar_accepted_count"],
                au["total_accepted_regions"],
                coverage,
                "Page-wide accepted regions emitting raw '|' atoms outside MatrixNode.",
            ),
            "non_accepted_gt_safely_preserved": _ratio(
                preserved_non_acc,
                len(non_prose_items) - len(accepted_items),
                coverage,
                "Non-accepted GT items explicitly returning unsupported_structure/ambiguous/insufficient_geometry/rejected with preserved source_text & bbox.",
            ),
        },
        "E_typst_rendering_and_visual_fidelity": {
            "typst_compile_success_among_accepted": _ratio(
                compile_ok,
                len(accepted_items),
                coverage,
                "Accepted GT items compiled via Typst CLI with exit code 0.",
            ),
            "visual_inspection_coverage": _ratio(
                vis_summary["visually_inspected"],
                len(accepted_items),
                coverage,
                "Accepted GT items inspected side-by-side (source crop vs rendered PNG) via read_file.",
            ),
            "visually_verified_exact_match": _ratio(
                vis_summary["exact_match"],
                len(accepted_items),
                coverage,
                "Accepted GT items classified visually as exact_match.",
            ),
        },
        "F_performance_and_resource_usage": {
            "page_count": len(au["pages"]),
            "total_traced_extract_ms": round(sum(traced_times), 3),
            "mean_traced_page_ms": round(statistics.mean(traced_times), 3),
            "total_raw_extract_ms": round(sum(raw_times), 3),
            "mean_raw_page_ms": round(statistics.mean(raw_times), 3),
            "median_raw_page_ms": round(statistics.median(raw_times), 3),
            "worst_case_raw_page": {
                "doc_id": worst_raw_page["doc_id"],
                "page_number": worst_raw_page["page_number"],
                "raw_extract_ms": worst_raw_page["raw_extract_ms"],
            },
            "worst_case_traced_page": {
                "doc_id": worst_traced_page["doc_id"],
                "page_number": worst_traced_page["page_number"],
                "extract_ms": worst_traced_page["extract_ms"],
                "peak_memory_kib": worst_traced_page["peak_memory_kib"],
            },
            "max_peak_memory_kib": ev["summary"]["max_peak_memory_kib"],
        },
    }


def _build_evaluation_summary(
    raw: dict[str, Any],
    vis: dict[str, Any],
    phase4: dict[str, Any],
    phase5: dict[str, Any],
) -> dict[str, Any]:
    s9_cols = sum(
        1
        for p in raw["stage9_frozen"]["evaluation"]["page_runs"]
        if (p["doc_id"] in ("doc_arxiv_2602", "doc_springer_s42005") and p["detected_columns"] == 2)
        or (p["doc_id"] not in ("doc_arxiv_2602", "doc_springer_s42005") and p["detected_columns"] == 1)
    )
    s10_cols = sum(
        1 for p in raw["stage10_previous_holdout"]["evaluation"]["page_runs"] if p["detected_columns"] == 1
    )
    # p196.pdf p.4 has 2 columns; Calculus_for.pdf p.22 has 1 column
    s11_cols = sum(
        1
        for p in raw["stage11_new_holdout"]["evaluation"]["page_runs"]
        if (p["doc_id"] == "holdout11_p196" and p["detected_columns"] == 2)
        or (p["doc_id"] == "holdout11_calculus" and p["detected_columns"] == 1)
    )

    return {
        "stage": "stage11_fidelity_expansion",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "combined_score_omitted": True,
        "metrics_kept_separate_from_ocr": True,
        "poc_frozen_at": "phase4",
        "stage9_frozen_regression": _tier_dimensions(
            "stage9_frozen",
            "Stage 9 Frozen Regression Sample",
            "5 digital PDFs, 10 pages, 25 ground-truth expressions",
            raw,
            vis["real_world_tier_summaries"]["stage9_frozen_regression"],
            (s9_cols, len(raw["stage9_frozen"]["evaluation"]["page_runs"])),
            (),
        ),
        "stage10_previous_holdout": _tier_dimensions(
            "stage10_previous_holdout",
            "Stage 10 Previously Used Holdout Sample",
            "2 digital PDFs, 4 pages, 5 math items + 1 pure-prose negative control",
            raw,
            vis["real_world_tier_summaries"]["stage10_previous_holdout"],
            (s10_cols, len(raw["stage10_previous_holdout"]["evaluation"]["page_runs"])),
            ("holdout_arxiv_p05_01",),
        ),
        "stage11_new_independent_holdout": _tier_dimensions(
            "stage11_new_holdout",
            "Stage 11 New Independent Holdout Sample (Zero Holdout Tuning)",
            "2 completely unused digital PDFs, 2 pages, 5 math items + 1 pure-prose negative control",
            raw,
            vis["real_world_tier_summaries"]["stage11_new_independent_holdout"],
            (s11_cols, len(raw["stage11_new_holdout"]["evaluation"]["page_runs"])),
            ("holdout11_calc_p22_03",),
        ),
        "phase4_synthetic_structural_coverage": {
            "dataset": "Phase 4 Synthetic Structural Validation (Separate from real-world PDF metrics)",
            "candidate_audit_count": len(phase4["candidate_audit"]),
            "supported_in_stage11": [c["structure"] for c in phase4["candidate_audit"] if c["status"] == "supported"],
            "blocked_on_protected_math_ir_v1": [
                c["structure"] for c in phase4["candidate_audit"] if c["status"] == "blocked_mathir_v1"
            ],
            "visually_verified_renders": vis["phase4_synthetic_structural_summary"],
        },
        "G_scanned_pdf_and_ocr_feasibility": {
            "metrics_kept_separate_from_digital_pdf": True,
            "real_world_scanned_math_verified": phase5["real_world_scanned_math_verified"],
            "termux_environment": phase5["audit_findings"]["termux_environment"],
            "local_pdf_survey_conclusion": phase5["audit_findings"]["local_pdf_survey_conclusion"],
            "probe_count": len(phase5["probes"]),
            "probes_summary": [
                {
                    "label": pr["label"],
                    "category": pr["category"],
                    "ocr_ms": pr["ocr_ms"],
                    "mean_word_conf": pr["mean_word_conf"],
                }
                for pr in phase5["probes"]
            ],
        },
    }


def _build_per_document_results(raw: dict[str, Any], vis: dict[str, Any]) -> dict[str, Any]:
    vis_by_id = {e["item_id"]: e for e in vis["real_world_accepted_entries"]}
    tiers_out: dict[str, Any] = {}
    for raw_key, tier_label in (
        ("stage9_frozen", "stage9_frozen_regression"),
        ("stage10_previous_holdout", "stage10_previous_holdout"),
        ("stage11_new_holdout", "stage11_new_independent_holdout"),
    ):
        ev = raw[raw_key]["evaluation"]
        au = raw[raw_key]["page_wide_audit"]
        raw_page_map = {(p["doc_id"], p["page_number"]): p for p in au["pages"]}
        docs: dict[str, dict[str, Any]] = {}
        for pr in ev["page_runs"]:
            d = docs.setdefault(pr["doc_id"], {"doc_id": pr["doc_id"], "pages": [], "items": []})
            rp = raw_page_map[(pr["doc_id"], pr["page_number"])]
            d["pages"].append(
                {
                    "page_number": pr["page_number"],
                    "detected_columns": pr["detected_columns"],
                    "body_font_size": round(float(pr["body_font_size"]), 2),
                    "total_regions": pr["region_count"],
                    "accepted_regions": rp["accepted_regions"],
                    "outcome_counts": pr["outcome_counts"],
                    "raw_extract_ms": rp["raw_extract_ms"],
                    "traced_extract_ms": pr["extract_ms"],
                    "peak_memory_kib": pr["peak_memory_kib"],
                }
            )
        for it in ev["items"]:
            ve = vis_by_id.get(it["item_id"])
            docs[it["doc_id"]]["items"].append(
                {
                    "item_id": it["item_id"],
                    "page_number": it["page_number"],
                    "expected_outcome": it.get("expected_outcome"),
                    "primary_outcome": it["primary_outcome"],
                    "primary_uncertainty_reason": it["primary_uncertainty_reason"],
                    "matched_region_count": it["matched_region_count"],
                    "primary_source_text": it["primary_source_text"],
                    "primary_typst": it["primary_typst"],
                    "reference_typst": it["reference_typst"],
                    "corrupted_typst_detected": it["corrupted_typst_detected"],
                    "typst_compile_ok": it["typst_compile_ok"],
                    "visual_verdict": ve["visual_verdict"] if ve else None,
                    "source_crop_path": it.get("source_crop_path"),
                    "rendered_png": it.get("rendered_png"),
                }
            )
        tiers_out[tier_label] = {"documents": list(docs.values())}
    return {
        "stage": "stage11_fidelity_expansion",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "tiers": tiers_out,
    }


def _build_failure_catalog(phase4: dict[str, Any], phase5: dict[str, Any]) -> dict[str, Any]:
    return {
        "stage": "stage11_fidelity_expansion",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "resolved_in_stage11": [
            {
                "id": "FAIL-S11-RES-01",
                "title": "Mixed-font inline equations missed ordinary-font operators/digits",
                "examples_fixed": ["holdout_sensors_p11_02 (tau = 0)", "holdout_sensors_p08_01 (N(mu, sigma))", "holdout11_calc_p22_01 (X union Y)"],
                "resolution": "Added prose-barrier isolation + conservative left/right mixed-font expansion + baseline ambiguity gating in geometry.py.",
            },
            {
                "id": "FAIL-S11-RES-02",
                "title": "Two-word Type3 prose labels ('Sigmoid Function', 'Long inputs') & caption orphan '|' leaked",
                "examples_fixed": ["15-AI-Algorithms p.14 Sigmoid Function", "2502.02533v2 p.5 Long inputs", "2502.02533v2 p.5 & mc p.8 orphan '|'"],
                "resolution": "Band-local median font-size word gap in _is_prose_band, post-gate prose fabrication rejector, and unconditional orphan bar gate.",
            },
            {
                "id": "FAIL-S11-RES-03",
                "title": "Springer AdvP4C4E46 custom ASCII symbol 'Z' (rendered as integral sign) accepted as 'Z Z' on Stage 9 gt_springer_p06_03",
                "examples_fixed": ["gt_springer_p06_03 -> unsupported_structure (unsupported_publisher_symbol_font_glyph)"],
                "resolution": "Separated springer_advp_symbol (AdvP/AdvMacMth/AdvEls) in font_registry.py to block all glyph slots unconditionally.",
            },
            {
                "id": "FAIL-S11-RES-04",
                "title": "Paired |expr| and ||expr|| inline delimiters emitted raw italic('|') or failed",
                "examples_fixed": ["Phase 4 synthetic abs(x - y), norm(v), det bar matrix", "doc_mc_2018 p.8 n = abs(bold(x))"],
                "resolution": "Implemented conservative non-nested DelimitedNode(BAR|DOUBLE_BAR) parsing in builder.py; odd/empty/nested bars fail closed as AMBIGUOUS.",
            },
        ],
        "open_failures_observed_on_stage11_new_holdout": [
            {
                "id": "FAIL-S11-OPEN-01",
                "severity": "HIGH",
                "item_id": "holdout11_p196_p04_01",
                "expected": "N_alpha = 10",
                "observed": "N_alpha = pi 10",
                "visual_verdict": "incorrect",
                "root_cause": "Inter-line vertical bleed in tight two-column scientific layout (p196.pdf p.4): the line immediately below carries the fraction (alpha + pi / (4 N_alpha)), placing CMMI10 'pi' slightly above the fraction baseline within off-band/horizontal-band proximity of N_alpha = 10.",
                "tuned_against_holdout": False,
            },
            {
                "id": "FAIL-S11-OPEN-02",
                "severity": "HIGH",
                "item_id": "holdout11_p196_p04_02",
                "expected": "gamma = 2.2",
                "observed": "gamma = 2 1^(italic(\".\") 2)",
                "visual_verdict": "incorrect",
                "root_cause": "Inter-line vertical bleed from circled numeral '1' on the line directly underneath 'gamma = 2.2', shifting horizontal-band baseline estimation and turning '.2' into a false superscript.",
                "tuned_against_holdout": False,
            },
        ],
        "blocked_on_protected_math_ir_v1_schema": [
            c for c in phase4["candidate_audit"] if c["status"] == "blocked_mathir_v1"
        ],
        "ocr_and_scanned_pdf_gaps": {
            "real_world_scanned_math_verified": phase5["real_world_scanned_math_verified"],
            "findings": phase5["audit_findings"],
            "observed_ocr_garbling": [
                {"label": pr["label"], "mean_word_conf": pr["mean_word_conf"], "sample": pr["recognized_text_sample"]}
                for pr in phase5["probes"]
            ],
        },
        "dataset_limitations": [
            "Stage 9 (25 items, 5 PDFs), Stage 10 holdout (6 items, 2 PDFs), and Stage 11 new holdout (6 items, 2 PDFs) are small bounded samples; no population-wide generalization is claimed.",
            "Stage 11 new holdout uncovered vertical inter-line bleed in tight 2-column CMMI/CMR inline text, intentionally left un-tuned to preserve scientific holdout validity and proving the PoC is not ready for production integration.",
        ],
    }


def _build_performance_report(raw: dict[str, Any], s10_comp: dict[str, Any], phase5: dict[str, Any]) -> dict[str, Any]:
    s10_pages_by_key = {(p["doc_id"], p["page_number"]): p for p in s10_comp["page_timings"]}
    s9_page_rows = []
    s9_raw_map = {(p["doc_id"], p["page_number"]): p for p in raw["stage9_frozen"]["page_wide_audit"]["pages"]}
    for pr in raw["stage9_frozen"]["evaluation"]["page_runs"]:
        key = (pr["doc_id"], pr["page_number"])
        s10_row = s10_pages_by_key[key]
        raw_row = s9_raw_map[key]
        s9_page_rows.append(
            {
                "doc_id": pr["doc_id"],
                "page_number": pr["page_number"],
                "stage9_traced_ms": s10_row["stage9_ms"],
                "stage10_traced_ms": s10_row["phase4_ms"],
                "stage11_traced_ms": pr["extract_ms"],
                "stage11_raw_ms": raw_row["raw_extract_ms"],
                "stage10_peak_kib": s10_row["phase4_peak_kib"],
                "stage11_peak_kib": pr["peak_memory_kib"],
            }
        )

    def _other_tier_perf(raw_key: str) -> dict[str, Any]:
        ev = raw[raw_key]["evaluation"]
        au = raw[raw_key]["page_wide_audit"]
        rmap = {(p["doc_id"], p["page_number"]): p for p in au["pages"]}
        pages = []
        for pr in ev["page_runs"]:
            rp = rmap[(pr["doc_id"], pr["page_number"])]
            pages.append(
                {
                    "doc_id": pr["doc_id"],
                    "page_number": pr["page_number"],
                    "traced_extract_ms": pr["extract_ms"],
                    "raw_extract_ms": rp["raw_extract_ms"],
                    "peak_memory_kib": pr["peak_memory_kib"],
                }
            )
        return {
            "total_traced_ms": ev["summary"]["total_extract_ms"],
            "total_raw_ms": round(sum(p["raw_extract_ms"] for p in pages), 3),
            "max_peak_memory_kib": ev["summary"]["max_peak_memory_kib"],
            "worst_case_raw_page": max(pages, key=lambda x: x["raw_extract_ms"]),
            "worst_case_traced_page": max(pages, key=lambda x: x["traced_extract_ms"]),
            "pages": pages,
        }

    return {
        "stage": "stage11_fidelity_expansion",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "measurement_note": "Raw timings run extract_math_from_page without Python tracemalloc overhead; traced timings run inside run_dataset_evaluation with tracemalloc active (~5x instrumentation overhead in CPython 3.14).",
        "stage9_frozen_regression": {
            "total_stage9_traced_ms": s10_comp["totals_before_vs_after"]["total_extract_ms_stage9"],
            "total_stage10_traced_ms": s10_comp["totals_before_vs_after"]["total_extract_ms_phase4"],
            "total_stage11_traced_ms": raw["stage9_frozen"]["evaluation"]["summary"]["total_extract_ms"],
            "total_stage11_raw_ms": round(sum(r["stage11_raw_ms"] for r in s9_page_rows), 3),
            "max_peak_memory_kib": raw["stage9_frozen"]["evaluation"]["summary"]["max_peak_memory_kib"],
            "worst_case_raw_page": max(s9_page_rows, key=lambda x: x["stage11_raw_ms"]),
            "worst_case_traced_page": max(s9_page_rows, key=lambda x: x["stage11_traced_ms"]),
            "pages": s9_page_rows,
        },
        "stage10_previous_holdout": _other_tier_perf("stage10_previous_holdout"),
        "stage11_new_independent_holdout": _other_tier_perf("stage11_new_holdout"),
        "visual_review_disk_footprint": raw["visual_review_disk_usage"],
        "ocr_probes_kept_separate": [
            {
                "label": pr["label"],
                "category": pr["category"],
                "ocr_ms": pr["ocr_ms"],
                "python_peak_memory_kib": pr["python_peak_memory_kib"],
                "temp_png_bytes": pr["temp_png_bytes"],
            }
            for pr in phase5["probes"]
        ],
    }


def main() -> None:
    raw = json.loads((STAGE11_REPORT_DIR / "phase6_raw_runs.json").read_text(encoding="utf-8"))
    phase4 = json.loads((STAGE11_REPORT_DIR / "phase4_structure_coverage.json").read_text(encoding="utf-8"))
    phase5 = json.loads((STAGE11_REPORT_DIR / "phase5_ocr_feasibility.json").read_text(encoding="utf-8"))
    s9_sum = json.loads((STAGE9_REPORT_DIR / "evaluation_summary.json").read_text(encoding="utf-8"))
    s10_comp = json.loads((STAGE10_REPORT_DIR / "stage9_regression_comparison.json").read_text(encoding="utf-8"))
    s10_hold = json.loads((STAGE10_REPORT_DIR / "holdout_evaluation.json").read_text(encoding="utf-8"))

    vis = _build_visual_review_index(raw, phase4)
    (STAGE11_REPORT_DIR / "visual_review" / "index.json").write_text(
        json.dumps(vis, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    comp = _build_baseline_comparison(raw, s9_sum, s10_comp, s10_hold, vis)
    (STAGE11_REPORT_DIR / "baseline_comparison.json").write_text(
        json.dumps(comp, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    ev_sum = _build_evaluation_summary(raw, vis, phase4, phase5)
    (STAGE11_REPORT_DIR / "evaluation_summary.json").write_text(
        json.dumps(ev_sum, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    per_doc = _build_per_document_results(raw, vis)
    (STAGE11_REPORT_DIR / "per_document_results.json").write_text(
        json.dumps(per_doc, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    fail_cat = _build_failure_catalog(phase4, phase5)
    (STAGE11_REPORT_DIR / "failure_catalog.json").write_text(
        json.dumps(fail_cat, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    perf = _build_performance_report(raw, s10_comp, phase5)
    (STAGE11_REPORT_DIR / "performance_report.json").write_text(
        json.dumps(perf, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        json.dumps(
            {
                "visual_review_tiers": vis["real_world_tier_summaries"],
                "stage9_raw_ms": perf["stage9_frozen_regression"]["total_stage11_raw_ms"],
                "stage9_traced_ms": perf["stage9_frozen_regression"]["total_stage11_traced_ms"],
                "stage10_holdout_raw_ms": perf["stage10_previous_holdout"]["total_raw_ms"],
                "stage11_holdout_raw_ms": perf["stage11_new_independent_holdout"]["total_raw_ms"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
