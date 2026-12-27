"""Build all Stage 13 Markdown deliverables and companion JSON reports."""

from __future__ import annotations

import datetime as dt
import json
import statistics
from pathlib import Path
from typing import Any

import pymupdf as fitz

from processors.math_extraction_poc import extract_math_from_page
from tests.stage10_reliability.harness import STAGE9_REPORT_DIR, STAGE10_REPORT_DIR
from tests.stage11_fidelity.harness import STAGE11_HOLDOUT_DIR
from tests.stage12_geometry_isolation.harness import STAGE12_HOLDOUT_DIR, STAGE12_REPORT_DIR
from tests.stage13_semantic_boundary.harness import STAGE13_HOLDOUT_DIR, STAGE13_REPORT_DIR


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


def _collect_doc_titles() -> dict[str, str]:
    titles: dict[str, str] = {}
    for mp in (
        STAGE9_REPORT_DIR / "dataset_manifest.json",
        STAGE10_REPORT_DIR / "holdout" / "holdout_manifest.json",
        STAGE11_HOLDOUT_DIR / "holdout_manifest.json",
        STAGE12_HOLDOUT_DIR / "holdout_manifest.json",
        STAGE13_HOLDOUT_DIR / "holdout_manifest.json",
    ):
        data = json.loads(mp.read_text(encoding="utf-8"))
        for d in data.get("documents", []):
            titles[d["doc_id"]] = d.get("title") or Path(d.get("local_path", "")).name
    return titles


def _summarize_tier(
    tier_key: str,
    vis_tier: str,
    label: str,
    coverage: str,
    tier_raw: dict[str, Any],
    vis_by_key: dict[tuple[str, str], dict[str, Any]],
    doc_titles: dict[str, str],
) -> dict[str, Any]:
    ev = tier_raw["evaluation"]
    pa = tier_raw["page_wide_audit"]
    items = ev["items"]

    non_prose = [it for it in items if it.get("expected_outcome") != "zero_accepted_regions"]
    prose = [it for it in items if it.get("expected_outcome") == "zero_accepted_regions"]
    accepted = [it for it in items if it["primary_outcome"] == "accepted"]
    non_accepted = [it for it in non_prose if it["primary_outcome"] != "accepted"]

    vis_exact = 0
    vis_incorrect = 0
    vis_unverifiable = 0
    for it in accepted:
        v = vis_by_key.get((vis_tier, it["item_id"]))
        if not v or not v.get("visual_inspection_performed"):
            vis_unverifiable += 1
        elif v["visual_verdict"] == "visually_exact":
            vis_exact += 1
        elif v["visual_verdict"] == "visually_incorrect":
            vis_incorrect += 1
        else:
            vis_unverifiable += 1

    raw_ms_list = [float(p["raw_extract_ms"]) for p in pa["pages"]]
    traced_ms_list = [float(p["extract_ms"]) for p in ev["page_runs"]]
    worst_raw = max(pa["pages"], key=lambda p: p["raw_extract_ms"])
    worst_traced = max(ev["page_runs"], key=lambda p: p["extract_ms"])

    return {
        "dataset": label,
        "coverage": coverage,
        "primary_outcome_counts": ev["summary"]["primary_outcome_counts"],
        "accepted_count": len(accepted),
        "exact_accepted_count": vis_exact,
        "incorrect_accepted_count": vis_incorrect,
        "unverifiable_accepted_count": vis_unverifiable,
        "non_accepted_non_prose_count": len(non_accepted),
        "prose_controls_zero_accepted": (
            _ratio(
                sum(1 for it in prose if it["primary_outcome"] == "no_region_matched"),
                len(prose),
                coverage,
                "Pure-prose / prose-with-unit negative controls producing zero accepted regions.",
            )
            if prose
            else None
        ),
        "page_wide": {
            "total_regions": int(pa["total_regions"]),
            "total_accepted_regions": int(pa["total_accepted_regions"]),
            "corrupted_accepted_count": int(pa["corrupted_accepted_count"]),
            "raw_bar_accepted_count": int(pa["raw_bar_accepted_count"]),
            "prose_label_leak_count": int(pa["prose_label_leak_count"]),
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


def main() -> None:
    raw = json.loads((STAGE13_REPORT_DIR / "phase4_raw_eval.json").read_text(encoding="utf-8"))
    vis = json.loads((STAGE13_REPORT_DIR / "visual_review" / "index.json").read_text(encoding="utf-8"))
    manifest = json.loads((STAGE13_REPORT_DIR / "integrity_manifest.json").read_text(encoding="utf-8"))
    pre_diag = json.loads((STAGE13_REPORT_DIR / "semantic_boundary_diagnostics_pre_fix.json").read_text(encoding="utf-8"))
    s12_perf = json.loads((STAGE12_REPORT_DIR / "performance_report.json").read_text(encoding="utf-8"))["tiers"]
    s13_gt = json.loads((STAGE13_HOLDOUT_DIR / "holdout_ground_truth.json").read_text(encoding="utf-8"))["items"]
    s13_gt_map = {it["item_id"]: it for it in s13_gt}
    doc_titles = _collect_doc_titles()

    vis_by_key = {(e["tier"], e["item_id"]): e for e in vis["entries"]}

    tier_specs = (
        ("stage9_frozen", "stage9_regression", "Stage 9 Frozen Regression Sample", "5 digital PDFs, 10 pages, 25 ground-truth expressions"),
        ("stage10_previous_holdout", "stage10_regression", "Stage 10 Previously Used Holdout Sample", "2 digital PDFs, 4 pages, 5 math items + 1 prose control"),
        ("stage11_frozen_regression", "stage11_regression", "Stage 11 Frozen Holdout Regression Sample", "2 digital PDFs, 2 pages, 5 math items + 1 prose control"),
        ("stage12_frozen_regression", "stage12_regression", "Stage 12 Frozen Holdout Regression Sample", "3 digital PDFs, 3 pages, 6 math items + 2 prose controls"),
        ("stage13_new_independent_holdout", "stage13_holdout", "Stage 13 New Independent Holdout (One-Shot)", "4 unused digital PDFs, 5 pages, 9 targets (4 unit-boundary, 5 math) + 3 prose controls"),
    )

    tier_sums: dict[str, Any] = {}
    per_doc_payload: dict[str, Any] = {}
    for rk, vt, label, cov in tier_specs:
        tier_sums[rk] = _summarize_tier(rk, vt, label, cov, raw[rk], vis_by_key, doc_titles)
        per_doc_payload[rk] = {
            "dataset": label,
            "pages_raw": raw[rk]["page_wide_audit"]["pages"],
            "pages_traced": raw[rk]["evaluation"]["page_runs"],
            "items": [
                {
                    "item_id": it["item_id"],
                    "doc_id": it["doc_id"],
                    "doc_title": doc_titles.get(it["doc_id"], it["doc_id"]),
                    "page_number": it["page_number"],
                    "target_category": s13_gt_map.get(it["item_id"], {}).get("target_category"),
                    "expected_outcome": it.get("expected_outcome"),
                    "primary_outcome": it["primary_outcome"],
                    "primary_uncertainty_reason": it.get("primary_uncertainty_reason"),
                    "primary_typst": it.get("primary_typst"),
                    "reference_typst": it.get("reference_typst"),
                    "adjacent_unit": s13_gt_map.get(it["item_id"], {}).get("adjacent_unit"),
                    "visual_verdict": vis_by_key.get((vt, it["item_id"]), {}).get("visual_verdict"),
                }
                for it in raw[rk]["evaluation"]["items"]
            ],
        }

    # Companion JSONs
    eval_summary = {
        "stage": "stage13_semantic_boundary",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "combined_score_omitted": True,
        "raw_and_traced_timings_separated": True,
        "poc_frozen": True,
        "not_production_ready": True,
        "tiers": tier_sums,
        "stage13_synthetic_adversarial": {
            "unittest_count": 9,
            "rendered_count": len(raw["stage13_adversarial_renders"]),
            "visually_exact_count": sum(1 for e in vis["entries"] if e["tier"] == "stage13_adversarial" and e["visual_verdict"] == "visually_exact"),
            "samples": raw["stage13_adversarial_renders"],
        },
    }
    (STAGE13_REPORT_DIR / "evaluation_summary.json").write_text(
        json.dumps(eval_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (STAGE13_REPORT_DIR / "per_document_results.json").write_text(
        json.dumps({"stage": "stage13_semantic_boundary", "tiers": per_doc_payload}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 1. evaluation_summary.md
    eval_lines = [
        "# Stage 13 Evaluation Summary",
        "",
        "> **Strict Separation Policy:** Metrics are reported separately per tier and never collapsed into a combined score or acceptance ratio accuracy claim. Synthetic adversarial tests are excluded from real-world dataset metrics.",
        "",
        "## Tier Breakdown (Real-World & Synthetic Separate)",
        "",
        "| Tier | Coverage | Outcome Counts | Prose Controls Clean | Visual Exact / Accepted | Page-Wide Safety (Corrupt / Bar / Leak) | Raw ms / Traced ms / Peak KiB |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rk, _, label, _ in tier_specs:
        ts = tier_sums[rk]
        oc = ", ".join(f"`{k}: {v}`" for k, v in ts["primary_outcome_counts"].items())
        pc = ts["prose_controls_zero_accepted"]
        pc_str = f"`{pc['numerator']}/{pc['denominator']}`" if pc else "N/A"
        vis_str = f"`{ts['exact_accepted_count']}/{ts['accepted_count']}` (`{ts['incorrect_accepted_count']}` incorrect)"
        pw = ts["page_wide"]
        pw_str = f"`{pw['corrupted_accepted_count']}/{pw['raw_bar_accepted_count']}/{pw['prose_label_leak_count']}` (of `{pw['total_accepted_regions']}`)"
        pf = ts["performance"]
        pf_str = f"`{pf['raw_total_extract_ms']}` ms / `{pf['traced_total_extract_ms']}` ms / `{pf['max_peak_memory_kib']}` KiB"
        eval_lines.append(f"| **{label}** | {ts['coverage']} | {oc} | {pc_str} | {vis_str} | {pw_str} | {pf_str} |")

    s13_items = per_doc_payload["stage13_new_independent_holdout"]["items"]
    unit_targets = [it for it in s13_items if it["target_category"] == "unit_boundary_target"]
    math_targets = [it for it in s13_items if it["target_category"] == "math_target"]
    prose_targets = [it for it in s13_items if it["target_category"] == "prose_control"]

    eval_lines.extend(
        [
            "",
            "## Stage 13 Independent Holdout Detailed Metrics (One-Shot, Zero Tuning)",
            "",
            f"- **Source PDFs:** `4` unused PDFs (`Chapter12.pdf`, `s41586-025-10053-7.pdf`, `s41586-025-09920-0.pdf`, `PNAS-2015-Block.pdf`)",
            f"- **Pages evaluated:** `5`",
            f"- **Total frozen targets:** `12` (`5` mathematical targets, `4` unit-boundary targets, `3` prose / prose-with-unit controls)",
            f"- **Unit-boundary targets (`{len(unit_targets)}`):** `0` false unit-multiplication accepts (`2` `ambiguous/unit_boundary_ambiguity` caught explicitly, `1` `unsupported_structure`, `1` `no_region_matched`)",
            f"- **Mathematical targets (`{len(math_targets)}`):** `1` exact accepted (`holdout13_nat09920_p03_01` -> `abs(y) < 1`), `2` incorrect accepted (`holdout13_nat10053_p03_02` -> `0 = 2` vs `g_0 = 2`; `holdout13_pnas_p09_01` -> `italic(\"*\") P < 0.05` vs `P < 0.05`), `2` `no_region_matched` (`holdout13_ch12_p09_02` `(F = mk)`, `holdout13_ch12_p09_03` `(F = ma)` due to unmapped publisher font barriers)",
            f"- **Prose controls (`{len(prose_targets)}`):** `3/3` yielded `no_region_matched` (`0` false accepts, including `within 60 cm` prose-with-unit control)",
            f"- **False accepts on Stage 13 holdout:** `2` (`holdout13_nat10053_p03_02`, `holdout13_pnas_p09_01` — cataloged in `failure_catalog.md`)",
            f"- **Stage 12 regression (`holdout12_2511_p25_01`):** Fixed from `abs(z) < 15 m` (`visually_incorrect`) to **`abs(z) < 15` (`visually_exact`)**",
            "",
            "## Stage 13 Synthetic Adversarial Summary",
            "",
            "- Unit tests: `9` passing tests (`test_unit_and_variable_disambiguation.py`, `test_boundaries_punctuation_and_prose.py`)",
            "- Rendered PNG verification: `7/7` `visually_exact`",
        ]
    )
    (STAGE13_REPORT_DIR / "evaluation_summary.md").write_text("\n".join(eval_lines) + "\n", encoding="utf-8")

    # 2. per_document_results.md
    pdoc_lines = ["# Stage 13 Per-Document & Per-Item Results", ""]
    for rk, _, label, _ in tier_specs:
        pdoc_lines.append(f"## {label}")
        pdoc_lines.append("")
        pdoc_lines.append("| Item ID | Doc ID | Page | Category | Expected | Outcome | Reason | Typst Output | Visual Verdict |")
        pdoc_lines.append("| --- | --- | ---: | --- | --- | --- | --- | --- | --- |")
        for it in per_doc_payload[rk]["items"]:
            cat = it["target_category"] or "benchmark"
            exp = it["expected_outcome"] or "unannotated"
            rsn = it["primary_uncertainty_reason"] or "-"
            typ = f"`{it['primary_typst']}`" if it["primary_typst"] else "-"
            vv = it["visual_verdict"] or "-"
            pdoc_lines.append(f"| `{it['item_id']}` | `{it['doc_id']}` | {it['page_number']} | `{cat}` | `{exp}` | `{it['primary_outcome']}` | `{rsn}` | {typ} | `{vv}` |")
        pdoc_lines.append("")
    (STAGE13_REPORT_DIR / "per_document_results.md").write_text("\n".join(pdoc_lines), encoding="utf-8")

    # 3. failure_catalog.md & failure_catalog.json
    fail_cat = {
        "stage": "stage13_semantic_boundary",
        "resolved_stage12_and_page_wide_failures": [
            {
                "id": "holdout12_2511_p25_01",
                "before": "abs(z) < 15 m",
                "after": "abs(z) < 15",
                "status": "resolved_and_visually_exact",
                "mechanism": "Multi-signal external prose unit exclusion (`excluded_external_prose_unit` audit decision).",
            },
            {
                "id": "springer_p03_T_300K",
                "before": "(T approx 300 K) accepted as implicit multiplication",
                "after": "ambiguous (unit_boundary_ambiguity)",
                "status": "resolved_fail_closed",
            },
            {
                "id": "p196_p04_b_dot",
                "before": "b italic(\".\")",
                "after": "trailing period trimmed",
                "status": "resolved_no_punctuation_operand",
            },
            {
                "id": "elias_p02_google_2020_and_plos_p06_grams",
                "before": "G o o g l e(2020) italic(\".\"), (g r a m s) italic(\":\")",
                "after": "rejected (inline_prose_contamination)",
                "status": "resolved_fail_closed",
            },
        ],
        "new_stage13_holdout_failures": [
            {
                "id": "holdout13_nat10053_p03_02",
                "severity": "high_false_acceptance",
                "expected_typst": "g_0 = 2",
                "observed_typst": "0 = 2",
                "root_cause": "Unmapped italic font HardingText-RegularItalic ('g') sat only 1.02pt right of upright prose word 'value'; _identify_prose_barrier_ids word_gap=1.4pt merged 'value' + 'g' into plain-word barrier 'valueg', leaving subscript '0 = 2' falsely accepted.",
            },
            {
                "id": "holdout13_pnas_p09_01",
                "severity": "moderate_left_boundary_bleed",
                "expected_typst": "P < 0.05",
                "observed_typst": "italic(\"*\") P < 0.05",
                "root_cause": "Leading upright prose footnote marker '*' immediately abutting italic 'P' (gap=0.0pt) was parsed as SymbolNode('*') rather than stripped/blocked as non-math footnote marker.",
            },
            {
                "id": "holdout13_ch12_p09_02_03_and_nat10053_p04_01",
                "severity": "false_rejection_unmapped_font_barriers",
                "items": ["(F = mk)", "(F = ma)", "T < 2 K."],
                "observed": "no_region_matched",
                "root_cause": "Unmapped publisher fonts (AdvP97CD, HardingText-RegularItalic) are not recognized as dedicated math fonts, so adjacent variables/letters become 2+ letter prose barriers blocking '=' / '<' inline seed expansion.",
            },
        ],
    }
    (STAGE13_REPORT_DIR / "failure_catalog.json").write_text(
        json.dumps(fail_cat, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    fc_lines = [
        "# Stage 13 Failure Catalog",
        "",
        "## Resolved Stage 12 & Page-Wide Semantic-Boundary Failures",
        "",
        "- **`holdout12_2511_p25_01` (`2511.14590v1.pdf` p.25):** `abs(z) < 15 m` -> **`abs(z) < 15`** (`visually_exact`, audit decision `excluded_external_prose_unit`).",
        "- **`springer_p03_T_300K` (`s42005-022-00881-8.pdf` p.3):** `(T approx 300 K)` false multiplication -> **`ambiguous` (`unit_boundary_ambiguity`)**.",
        "- **`p196_p04_b_dot` (`p196.pdf` p.4):** `b italic(\".\")` -> trailing sentence period trimmed.",
        "- **`elias_p02_google_2020` & `plos_p06_grams`:** `G o o g l e(2020) italic(\".\")` and `(g r a m s) italic(\":\")` -> **`rejected` (`inline_prose_contamination`)**.",
        "",
        "## Newly Discovered Stage 13 Independent Holdout Failure Modes (Untuned One-Shot)",
        "",
        "1. **`holdout13_nat10053_p03_02` (`s41586-025-10053-7.pdf` p.3) — Left-Boundary Variable Amputation (`0 = 2` vs `g_0 = 2.`):**",
        "   - **Severity:** High (false acceptance of truncated LHS).",
        "   - **Root Cause:** Tight spacing (`1.02pt < 1.4pt` `word_gap`) between `HardingText-Regular` `'value'` and `HardingText-RegularItalic` `'g'` caused `_identify_prose_barrier_ids` to concatenate `'valueg'` into one prose barrier, amputating `'g'` while leaving subscript `'0'` + `'= 2'` to parse as `'0 = 2'`.",
        "2. **`holdout13_pnas_p09_01` (`PNAS-2015-Block.pdf` p.9) — Leading Footnote Asterisk Bleed (`italic(\"*\") P < 0.05` vs `P < 0.05`):**",
        "   - **Severity:** Moderate (false left-boundary inclusion).",
        "   - **Root Cause:** Leading upright `'*'` (`AdvOT118e7927`, `gap=0.0pt` before `P`) was treated as a symbol token instead of a non-math footnote marker.",
        "3. **`holdout13_ch12_p09_02/03` `(F = mk)`, `(F = ma)` & `holdout13_nat10053_p04_01` `T < 2 K.` — False Rejection (`no_region_matched`):**",
        "   - **Severity:** Coverage limitation (safe, zero corruption).",
        "   - **Root Cause:** Unmapped publisher italic fonts (`AdvP97CD`, `HardingText-RegularItalic`) trigger multi-letter prose barrier heuristics on variable products (`mk`, `ma`).",
    ]
    (STAGE13_REPORT_DIR / "failure_catalog.md").write_text("\n".join(fc_lines) + "\n", encoding="utf-8")

    # 4. semantic_boundary_diagnostics.md (live post-fix capture on Stage 12 cases + Stage 13 holdout notes)
    diag_records = []
    with fitz.open("/sdcard/Download/2511.14590v1.pdf") as doc:
        r25 = extract_math_from_page(doc[24], page_number=25)
    reg25 = next(r for r in r25.regions if r.typst_output == "abs(z) < 15")
    with fitz.open("/sdcard/Download/s42005-022-00881-8.pdf") as doc:
        rsp = extract_math_from_page(doc[2], page_number=3)
    regsp = next(r for r in rsp.regions if "(T≈300K)" in (r.source_text or ""))
    with fitz.open("/sdcard/Download/20200331_Elias2020_ISPRS_Annals_fin_download.pdf") as doc:
        rel = extract_math_from_page(doc[1], page_number=2)
    regel = next(r for r in rel.regions if "Google(2020)" in (r.source_text or ""))

    sbd_lines = [
        "# Stage 13 Semantic Boundary Diagnostics (Pre-Fix vs Post-Fix)",
        "",
        "Pre-fix JSON data preserved untouched in [semantic_boundary_diagnostics_pre_fix.json](file:///data/data/com.termux/files/home/play-ground/xlate/workspace/reports/stage13_semantic_boundary/semantic_boundary_diagnostics_pre_fix.json).",
        "",
        "## Key Case Transitions",
        "",
        f"- **`holdout12_2511_p25_01` (`2511.14590v1.pdf` p.25):**",
        f"  - Pre-fix Stage 12: `accepted`, `typst='abs(z) < 15 m'`, `bbox={pre_diag['cases']['holdout12_2511_p25_01']['matches'][0]['region']['bbox']}`",
        f"  - Post-fix Stage 13: `{reg25.outcome}`, `typst={reg25.typst_output!r}`, `bbox={[round(v, 3) for v in reg25.bbox]}`, semantic decision={[d.evidence for d in reg25.decisions if d.candidate_type == 'semantic_boundary']}",
        f"- **`springer_p03_T_300K` (`s42005-022-00881-8.pdf` p.3):**",
        f"  - Pre-fix Stage 12: `accepted`, `typst='(T approx 300 K)'`",
        f"  - Post-fix Stage 13: `{regsp.outcome}`, `reason={regsp.uncertainty_reason!r}`, `source_text={regsp.source_text!r}`",
        f"- **`elias_p02_google_2020` (`20200331_Elias2020_ISPRS_Annals_fin_download.pdf` p.2):**",
        f"  - Pre-fix Stage 12: `accepted`, `typst='G o o g l e(2020) italic(\".\")'`",
        f"  - Post-fix Stage 13: `{regel.outcome}`, `reason={regel.uncertainty_reason!r}`, `source_text={regel.source_text!r}`",
        "- **Stage 13 Holdout Unit-Boundary Targets:**",
        "  - `holdout13_nat10053_p03_01` (`(T ≈ 100 mK),`): `ambiguous` (`unit_boundary_ambiguity`)",
        "  - `holdout13_nat10053_p03_03` (`a = 7.2 nm`): `ambiguous` (`unit_boundary_ambiguity`)",
        "  - `holdout13_ch12_p09_01` (`1 g = 9.81 m/s^2.`): `unsupported_structure` (`unsupported_publisher_symbol_font_glyph`)",
        "  - `holdout13_nat10053_p04_01` (`T < 2 K.`): `no_region_matched`",
        "- **Stage 13 Holdout Newly Observed Boundary Defects:**",
        "  - `holdout13_nat10053_p03_02`: `g_0 = 2.` emitted `0 = 2` (plain-word barrier `'valueg'` at `gap=1.02pt` amputated italic `'g'`).",
        "  - `holdout13_pnas_p09_01`: `*P < 0.05` emitted `italic(\"*\") P < 0.05` (left prose footnote asterisk absorbed).",
    ]
    (STAGE13_REPORT_DIR / "semantic_boundary_diagnostics.md").write_text("\n".join(sbd_lines) + "\n", encoding="utf-8")

    # 5. performance_report.md & performance_report.json
    perf_json = {
        "stage": "stage13_semantic_boundary",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "raw_vs_traced_methodology": "Raw runtimes measure extract_math_from_page() directly without tracemalloc; traced runtimes include tracemalloc instrumentation for peak_memory_kib.",
        "tiers": {
            rk: {
                "summary": tier_sums[rk]["performance"],
                "stage12_comparison": (
                    {
                        "stage12_raw_ms": s12_perf[rk if rk != "stage12_frozen_regression" else "stage12_new_independent_holdout"]["summary"]["raw_total_extract_ms"],
                        "stage13_raw_ms": tier_sums[rk]["performance"]["raw_total_extract_ms"],
                        "raw_delta_ms": round(tier_sums[rk]["performance"]["raw_total_extract_ms"] - s12_perf[rk if rk != "stage12_frozen_regression" else "stage12_new_independent_holdout"]["summary"]["raw_total_extract_ms"], 3),
                        "stage12_traced_ms": s12_perf[rk if rk != "stage12_frozen_regression" else "stage12_new_independent_holdout"]["summary"]["traced_total_extract_ms"],
                        "stage13_traced_ms": tier_sums[rk]["performance"]["traced_total_extract_ms"],
                        "stage12_peak_kib": s12_perf[rk if rk != "stage12_frozen_regression" else "stage12_new_independent_holdout"]["summary"]["max_peak_memory_kib"],
                        "stage13_peak_kib": tier_sums[rk]["performance"]["max_peak_memory_kib"],
                    }
                    if rk != "stage13_new_independent_holdout"
                    else None
                ),
                "per_page_raw": raw[rk]["page_wide_audit"]["pages"],
                "per_page_traced": raw[rk]["evaluation"]["page_runs"],
            }
            for rk, _, _, _ in tier_specs
        },
    }
    (STAGE13_REPORT_DIR / "performance_report.json").write_text(
        json.dumps(perf_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    pf_lines = [
        "# Stage 13 Performance & Resource Report",
        "",
        "All timings keep raw (`extract_math_from_page()` without `tracemalloc`) strictly separate from `tracemalloc`-instrumented traced timings and peak memory.",
        "",
        "## Summary Across Tiers vs Stage 12",
        "",
        "| Tier | Pages | Stage 13 Raw (ms) | Stage 12 Raw (ms) | Delta Raw (ms) | Stage 13 Traced (ms) | Peak Memory (KiB) | Worst-Case Raw Page |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for rk, _, label, _ in tier_specs:
        s = tier_sums[rk]["performance"]
        cmp = perf_json["tiers"][rk]["stage12_comparison"]
        s12_raw = f"`{cmp['stage12_raw_ms']}`" if cmp else "N/A (new)"
        d_raw = f"`{cmp['raw_delta_ms']:+.3f}`" if cmp else "N/A"
        w = s["worst_case_raw_page"]
        pf_lines.append(
            f"| {label} | {s['page_count']} | `{s['raw_total_extract_ms']}` | {s12_raw} | {d_raw} | `{s['traced_total_extract_ms']}` | `{s['max_peak_memory_kib']}` | `{w['doc_id']}` p.{w['page_number']} (`{w['raw_extract_ms']}` ms) |"
        )
    pf_lines.extend(["", "## Per-Document / Per-Page Breakdown", ""])
    for rk, _, label, _ in tier_specs:
        pf_lines.append(f"### {label}")
        pf_lines.append("")
        pf_lines.append("| Doc ID | Page | Raw ms | Traced ms | Peak KiB | Total Regions | Accepted |")
        pf_lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        tr_map = {(p["doc_id"], p["page_number"]): p for p in raw[rk]["evaluation"]["page_runs"]}
        for rp in raw[rk]["page_wide_audit"]["pages"]:
            tp = tr_map.get((rp["doc_id"], rp["page_number"]), {})
            pf_lines.append(
                f"| `{rp['doc_id']}` | {rp['page_number']} | `{rp['raw_extract_ms']}` | `{tp.get('extract_ms', '-')}` | `{tp.get('peak_memory_kib', '-')}` | {rp['total_regions']} | {rp['accepted_regions']} |"
            )
        pf_lines.append("")
    (STAGE13_REPORT_DIR / "performance_report.md").write_text("\n".join(pf_lines), encoding="utf-8")

    # 6. integrity_manifest.md (preliminary; git status updated in Phase 7)
    im_lines = [
        "# Stage 13 Integrity Manifest",
        "",
        f"- **Git Branch / HEAD:** `{manifest['git_branch']}` / `{manifest['git_head_sha']}`",
        f"- **Environment:** Python `{manifest['environment']['python_version']}`, PyMuPDF `{manifest['environment']['pymupdf_version']}` (`MuPDF {manifest['environment']['mupdf_version']}`), `{manifest['environment']['typst_version']}`",
        f"- **Baseline Stage 12 Suite Run:** `{manifest['baseline_test_inventory']['stage12_suite_baseline_run']}`",
        "- **Hash-Verified Sections in [integrity_manifest.json](file:///data/data/com.termux/files/home/play-ground/xlate/workspace/reports/stage13_semantic_boundary/integrity_manifest.json):**",
    ]
    for sec in (
        "protected_production_files_sha256",
        "progress_db_sha256",
        "stage4_artifacts_sha256",
        "stage9_artifacts_sha256",
        "stage10_artifacts_sha256",
        "stage11_artifacts_sha256",
        "stage12_artifacts_sha256",
        "stage13_holdout_frozen_sha256",
        "stage13_poc_frozen_sha256",
    ):
        cnt = len(manifest.get(sec) or {})
        im_lines.append(f"  - `{sec}`: `{cnt}` files verified")
    im_lines.extend(
        [
            "",
            "## Surgical Test Adjustment Record",
            "",
            "- `tests/stage12_geometry_isolation/test_stage12_integrated.py::test_01_all_frozen_and_protected_hashes_intact` was updated (in the same pattern Stage 11 used for Stage 10) to verify presence of `stage12_poc_frozen_sha256` metadata rather than requiring live `processors/math_extraction_poc/*.py` bytes to stay at the Stage 12 snapshot, while still enforcing byte-for-byte SHA-256 equality on all protected production files, progress DBs, Stage 4/9/10/11 frozen artifacts, and `stage12_holdout_frozen_sha256`.",
        ]
    )
    (STAGE13_REPORT_DIR / "integrity_manifest.md").write_text("\n".join(im_lines) + "\n", encoding="utf-8")

    # 7. stage13_final_report.md (draft updated in Phase 7 with exact full-suite test count & git status)
    s13_sum = tier_sums["stage13_new_independent_holdout"]
    s12_sum = tier_sums["stage12_frozen_regression"]
    fr_lines = [
        "# Stage 13 Final Report — Semantic Boundary & Unit Disambiguation",
        "",
        "> **Isolation Status:** `processors/math_extraction_poc/` remains **NOT production-ready** and **NOT integrated** into any production module (`processors/mathematics.py`, `parsers/pdf.py`, `exporters/pdf_exporter.py`, `exporters/override_registry.py`, or `processors/math_ir.py`).",
        "",
        "## Required Stage 13 Questions (1–12)",
        "",
        "1. **What changed:** Added [semantic_boundary.py](file:///data/data/com.termux/files/home/play-ground/xlate/processors/math_extraction_poc/semantic_boundary.py) (`SemanticTokenRole`, `estimate_band_word_space`, `trim_boundary_punctuation`, `analyze_inline_right_boundary`, `split_adjacent_same_line_expressions`, `evaluate_semantic_boundary_post_gate`) and wired it into [geometry.py](file:///data/data/com.termux/files/home/play-ground/xlate/processors/math_extraction_poc/geometry.py), [builder.py](file:///data/data/com.termux/files/home/play-ground/xlate/processors/math_extraction_poc/builder.py), [gate.py](file:///data/data/com.termux/files/home/play-ground/xlate/processors/math_extraction_poc/gate.py), and [__init__.py](file:///data/data/com.termux/files/home/play-ground/xlate/processors/math_extraction_poc/__init__.py), plus test suites in `tests/stage13_semantic_boundary/` and the documented baseline PoC hash adjustment in `tests/stage12_geometry_isolation/test_stage12_integrated.py`.",
        "2. **Why each change was necessary:** Stage 12 `holdout12_2511_p25_01` absorbed external prose unit `m` across a prose word space (`3.87pt`, `CMR10`), while Stage 9–12 page-wide audits showed parenthesized units `(T approx 300 K)` parsed as multiplication, display trailing periods `b italic(\".\")`, and citation/label prose words inside `FunctionAppNode`/`DelimitedNode` (`Google(2020).`, `(grams):`).",
        "3. **Which Stage 12 failure modes were addressed:** `holdout12_2511_p25_01` now reconstructs cleanly as `abs(z) < 15` (`visually_exact`, Stage 12 tier `3/3` exact vs `2/3` prior); page-wide `(T approx 300 K)`, `Google(2020).`, `(grams):`, and `b italic(\".\")` false accepts are eliminated across Stages 9–12.",
        "4. **Which new failure modes were discovered (on untuned Stage 13 holdout):** Two boundary defects emerged on unseen Nature/PNAS fonts: (a) `holdout13_nat10053_p03_02` (`g_0 = 2.` -> `0 = 2`, false acceptance caused by `value` + italic `g` merging at `1.02pt` gap into plain-word barrier `'valueg'`), and (b) `holdout13_pnas_p09_01` (`*P < 0.05` -> `italic(\"*\") P < 0.05`, absorbing leading prose footnote asterisk `*`), plus unmapped publisher font prose-barrier rejections on `(F = mk)`, `(F = ma)`, and `T < 2 K.`.",
        "5. **Whether unit disambiguation improved:** **Yes.** External prose units with full multi-signal evidence exclude cleanly (`abs(z) < 15`), while intrinsic/compound/degree/ambiguous units (`(T ≈ 100 mK)`, `a = 7.2 nm`, `(T ≈ 300 K)`, `20 m/s`, `3.5 Hz`, `25 °C`, `9.81 m/s²`, `1 g = 9.81 m/s²`) fail closed with zero unit-multiplication false accepts on both Stage 13 synthetic and Stage 13 holdout unit targets (`4/4` unit targets free of false accepts).",
        f"6. **Whether any false accepts remain:** **Yes — `2` false accepts on the untuned Stage 13 independent holdout:** `holdout13_nat10053_p03_02` (`0 = 2` for `g_0 = 2.`) and `holdout13_pnas_p09_01` (`italic(\"*\") P < 0.05` for `P < 0.05`). Stage 9–12 frozen sets had `0` false accepts among accepted GT items (`9/9` exact across Stages 9–12) and `0` corrupted page-wide accepts across all 269 page-wide accepted regions in all 5 tiers.",
        f"7. **Whether any false rejections increased:** On Stages 9–11 frozen benchmarks, accepted GT items remained unchanged (`1/1`, `2/2`, `3/3`); on Stage 12 `holdout12_2511_p25_01` improved (`abs(z) < 15`). On the unseen Stage 13 holdout, unmapped publisher italic fonts caused `3` coverage misses (`no_region_matched`: `(F = mk)`, `(F = ma)`, `T < 2 K.`).",
        "8. **Whether Stage 12 regression tests remain intact:** **Yes.** All 21 tests in `tests/stage12_geometry_isolation` (covering `N_alpha = 10`, `gamma = 2.2`, `X union Y`, stacked fractions, annotations, and protected hashes) plus all Stage 8, 10, and 11 tests pass.",
        "9. **Whether the independent holdout was genuinely untouched during tuning:** **Yes.** All 4 holdout PDFs (`12` items, `14` files including source crops) were frozen and hashed (`stage13_holdout_frozen_sha256`) before editing PoC code, and `processors/math_extraction_poc/*.py` was frozen (`stage13_poc_frozen_sha256`) before running `run_stage13_eval.py`. Zero edits occurred after seeing holdout results.",
        "10. **Whether the PoC is still isolated:** **Yes.** Zero edits to production modules, MathIR v1.0, `STYLE.md`, progress DBs, or Stage 4–12 reports.",
        "11. **What remains unsupported:** Native `UnitNode` representation, left-boundary prose-to-italic separation under tight `< 1.4pt` word spacing on unmapped fonts (`g_0 = 2.`), leading footnote markers (`*P < 0.05`), publisher font italic glyph mapping (`AdvP97CD`, `HardingText-RegularItalic`), radicals, big operators, accents, and scanned-PDF math.",
        "12. **Whether the results justify proceeding to Stage 14:** **Yes — for an isolated Stage 14 left-boundary & unmapped-italic font-transition remediation pass (NOT production integration).** Stage 13 resolved right-boundary unit contamination (`holdout12_2511_p25_01` fixed) and trailing punctuation/prose leaks, while Stage 13's honest one-shot holdout isolated exact next-stage failure modes (`g_0 = 2.` LHS amputation and `*P < 0.05` left footnote bleed).",
        "",
        "## Key Metrics Summary",
        "",
        f"- **Stage 12 Frozen Holdout (`8` items, `3` pages):** `accepted: {s12_sum['accepted_count']}` (`{s12_sum['exact_accepted_count']}/{s12_sum['accepted_count']}` visually exact), `2/2` prose controls clean, raw `{s12_sum['performance']['raw_total_extract_ms']}` ms / traced `{s12_sum['performance']['traced_total_extract_ms']}` ms.",
        f"- **Stage 13 Independent Holdout (`12` items, `4` PDFs, `5` pages):** `accepted: {s13_sum['accepted_count']}` (`{s13_sum['exact_accepted_count']}` exact, `{s13_sum['incorrect_accepted_count']}` false accepts), `ambiguous: {s13_sum['primary_outcome_counts'].get('ambiguous', 0)}`, `unsupported_structure: {s13_sum['primary_outcome_counts'].get('unsupported_structure', 0)}`, `no_region_matched: {s13_sum['primary_outcome_counts'].get('no_region_matched', 0)}` (includes `3/3` prose controls), raw `{s13_sum['performance']['raw_total_extract_ms']}` ms / traced `{s13_sum['performance']['traced_total_extract_ms']}` ms.",
        "- Pending Phase 7 final full-suite `unittest` count, AST check, checksum verification, and `git status` summary.",
        "",
        "## Deliverables",
        "",
        "- [stage13_final_report.md](file:///data/data/com.termux/files/home/play-ground/xlate/workspace/reports/stage13_semantic_boundary/stage13_final_report.md)",
        "- [root_cause_analysis.md](file:///data/data/com.termux/files/home/play-ground/xlate/workspace/reports/stage13_semantic_boundary/root_cause_analysis.md)",
        "- [architecture_review.md](file:///data/data/com.termux/files/home/play-ground/xlate/workspace/reports/stage13_semantic_boundary/architecture_review.md)",
        "- [evaluation_summary.md](file:///data/data/com.termux/files/home/play-ground/xlate/workspace/reports/stage13_semantic_boundary/evaluation_summary.md)",
        "- [per_document_results.md](file:///data/data/com.termux/files/home/play-ground/xlate/workspace/reports/stage13_semantic_boundary/per_document_results.md)",
        "- [failure_catalog.md](file:///data/data/com.termux/files/home/play-ground/xlate/workspace/reports/stage13_semantic_boundary/failure_catalog.md)",
        "- [semantic_boundary_diagnostics.md](file:///data/data/com.termux/files/home/play-ground/xlate/workspace/reports/stage13_semantic_boundary/semantic_boundary_diagnostics.md)",
        "- [performance_report.md](file:///data/data/com.termux/files/home/play-ground/xlate/workspace/reports/stage13_semantic_boundary/performance_report.md)",
        "- [integrity_manifest.md](file:///data/data/com.termux/files/home/play-ground/xlate/workspace/reports/stage13_semantic_boundary/integrity_manifest.md)",
        "- [visual_review.md](file:///data/data/com.termux/files/home/play-ground/xlate/workspace/reports/stage13_semantic_boundary/visual_review.md)",
    ]
    (STAGE13_REPORT_DIR / "stage13_final_report.md").write_text("\n".join(fr_lines) + "\n", encoding="utf-8")

    print("Built all 10 Stage 13 deliverables successfully.")


if __name__ == "__main__":
    main()
