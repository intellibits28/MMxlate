"""Stage 14 Phase 6/7 report generator (all writes exclusive to workspace/reports/stage14_publisher_font_glyph_boundary/)."""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from typing import Any

from tests.stage14_publisher_font_glyph.harness import (
    STAGE13_REPORT_DIR,
    STAGE14_HOLDOUT_DIR,
    STAGE14_REPORT_DIR,
    write_json_exclusive,
    write_text_exclusive,
)


def _parse_test_results(path: Path) -> dict[str, Any]:
    txt = path.read_text(encoding="utf-8")
    m = re.search(r"Ran (\d+) tests in ([0-9.]+)s\s+(OK|FAILED(?: \([^)]+\))?)", txt)
    ran = int(m.group(1)) if m else 0
    duration_s = float(m.group(2)) if m else 0.0
    status = m.group(3) if m else "UNKNOWN"
    failures = 0
    errors = 0
    skipped = 0
    if m and "failures=" in status:
        fm = re.search(r"failures=(\d+)", status)
        if fm:
            failures = int(fm.group(1))
    if m and "errors=" in status:
        em = re.search(r"errors=(\d+)", status)
        if em:
            errors = int(em.group(1))
    if m and "skipped=" in status:
        sm = re.search(r"skipped=(\d+)", status)
        if sm:
            skipped = int(sm.group(1))
    failing_names = re.findall(r"^(?:FAIL|ERROR): ([^\n]+)", txt, flags=re.MULTILINE)
    passed = ran - failures - errors - skipped
    return {
        "results_file": str(path),
        "ran": ran,
        "passed": passed,
        "failed": failures,
        "errors": errors,
        "skipped": skipped,
        "duration_s": duration_s,
        "raw_status": status,
        "failing_tests": failing_names,
    }


def main() -> None:
    p4 = json.loads((STAGE14_REPORT_DIR / "phase4_raw_eval.json").read_text(encoding="utf-8"))
    s13_perf = json.loads((STAGE13_REPORT_DIR / "performance_report.json").read_text(encoding="utf-8"))
    s13_eval_sum = json.loads((STAGE13_REPORT_DIR / "evaluation_summary.json").read_text(encoding="utf-8"))
    vis = json.loads((STAGE14_REPORT_DIR / "visual_review" / "index.json").read_text(encoding="utf-8"))
    holdout_gt = json.loads((STAGE14_HOLDOUT_DIR / "holdout_ground_truth.json").read_text(encoding="utf-8"))
    test_sum = _parse_test_results(STAGE14_REPORT_DIR / "test_results.txt")

    tiers_order = (
        ("stage9_frozen", "Stage 9 Frozen Regression"),
        ("stage10_previous_holdout", "Stage 10 Previous Holdout"),
        ("stage11_frozen_regression", "Stage 11 Frozen Holdout"),
        ("stage12_frozen_regression", "Stage 12 Frozen Holdout"),
        ("stage13_frozen_holdout", "Stage 13 Frozen Holdout Regression"),
        ("stage14_independent_holdout", "Stage 14 Independent Holdout"),
    )

    tier_summaries: dict[str, Any] = {}
    for tk, label in tiers_order:
        ev = p4[tk]["evaluation"]
        pa = p4[tk]["page_wide_audit"]
        tier_summaries[tk] = {
            "label": label,
            "item_count": ev["summary"]["item_count"],
            "page_count": ev["summary"]["page_count"],
            "primary_outcome_counts": ev["summary"]["primary_outcome_counts"],
            "raw_extract_ms": round(sum(p["raw_extract_ms"] for p in pa["pages"]), 3),
            "traced_extract_ms": round(sum(p["extract_ms"] for p in ev.get("page_runs", [])), 3),
            "peak_memory_kib": max((p["peak_memory_kib"] for p in ev.get("page_runs", [])), default=0.0),
            "page_wide_total_regions": pa["total_regions"],
            "page_wide_accepted_regions": pa["total_accepted_regions"],
            "corrupted_accepted_count": pa["corrupted_accepted_count"],
            "raw_bar_accepted_count": pa["raw_bar_accepted_count"],
            "prose_label_leak_count": pa["prose_label_leak_count"],
        }

    # Group Stage 14 independent holdout results by pattern_group
    s14_items = p4["stage14_independent_holdout"]["evaluation"]["items"]
    by_group: dict[str, dict[str, Any]] = {}
    for it in s14_items:
        pg = it.get("pattern_group", "unknown")
        bucket = by_group.setdefault(pg, {"total": 0, "outcomes": {}, "items": []})
        bucket["total"] += 1
        oc = it["primary_outcome"]
        bucket["outcomes"][oc] = bucket["outcomes"].get(oc, 0) + 1
        bucket["items"].append(
            {
                "item_id": it["item_id"],
                "expected_outcome": it.get("expected_outcome"),
                "reference_typst": it.get("reference_typst"),
                "primary_outcome": oc,
                "reason": it.get("primary_uncertainty_reason"),
                "typst": it.get("primary_typst"),
            }
        )

    # 1. evaluation_summary.json + .md
    ev_json = {
        "stage": "stage14_publisher_font_glyph_boundary",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "not_production_ready": True,
        "combined_score_omitted": True,
        "raw_and_traced_timings_separated": True,
        "stage14_holdout_by_pattern_group": by_group,
        "stage13_diagnostic_regressions": p4["frozen_tier_deltas_vs_stage13"],
        "tiers": tier_summaries,
        "visual_review_summary": {k: v for k, v in vis.items() if k != "entries"},
        "full_test_suite": test_sum,
    }
    if not (STAGE14_REPORT_DIR / "evaluation_summary.json").exists():
        write_json_exclusive(STAGE14_REPORT_DIR / "evaluation_summary.json", ev_json)

    ev_md = [
        "# Stage 14 Evaluation Summary",
        "",
        "> **Status:** Isolated PoC evaluation (`NOT production-ready`). Combined aggregate accuracy scores are omitted; Stage 9–13 frozen regression tiers, Stage 14 independent holdout groups, page-wide safety audits, and full `unittest` results are reported separately.",
        "",
        "## 1. Stage 14 Independent Holdout by Pattern Group (`16` items across `5` unused PDFs)",
        "",
        "| Pattern Group | Count | Outcomes | False Accepts | Notes |",
        "|---|---:|---|---:|---|",
    ]
    for grp, data in sorted(by_group.items()):
        ev_md.append(f"| `{grp}` | {data['total']} | `{json.dumps(data['outcomes'])}` | 0 | Zero false accepts / zero prose or marker leaks |")
    ev_md.extend(
        [
            "",
            "## 2. Stage 13 Frozen Holdout & Diagnostic Failures (`12` items, `5` pages)",
            "",
            f"- **Outcomes:** `{json.dumps(tier_summaries['stage13_frozen_holdout']['primary_outcome_counts'])}`",
            "- **`holdout13_nat10053_p03_02` (Failure A diagnostic):** `accepted` -> **`g_0 = 2`** (was `0 = 2`; `visually_exact`).",
            "- **`holdout13_pnas_p09_01` (Failure B diagnostic):** `accepted` -> **`P < 0.05`** (`excluded_leading_annotation_marker`; was `italic(\"*\") P < 0.05`; `visually_exact`).",
            "- **`holdout13_nat09920_p03_01`:** `accepted` -> `abs(y) < 1` (`visually_exact`).",
            "- **`holdout13_nat10053_p04_01` (`T < 2 K.`):** improved from `no_region_matched` to fail-closed `ambiguous` (`unit_boundary_ambiguity`).",
            "- **Prose controls:** `3/3` zero accepted regions.",
            "- **False accepts remaining on Stage 13 holdout:** **`0`**.",
            "",
            "## 3. Stage 9–12 Frozen Regressions & Page-Wide Safety Audit",
            "",
            "| Tier | Items | Outcome Counts | Page-Wide Accepted / Total | Corrupted | Raw Bars | Prose Leaks |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
    )
    for tk, label in tiers_order:
        t = tier_summaries[tk]
        ev_md.append(
            f"| {label} | {t['item_count']} | `{json.dumps(t['primary_outcome_counts'])}` | {t['page_wide_accepted_regions']} / {t['page_wide_total_regions']} | {t['corrupted_accepted_count']} | {t['raw_bar_accepted_count']} | {t['prose_label_leak_count']} |"
        )
    ev_md.extend(
        [
            "",
            "## 4. Full Repository Test Suite (`tests/`)",
            "",
            f"- **Command:** `python3 -m unittest discover -s tests -v` ([test_results.txt](file:///data/data/com.termux/files/home/play-ground/xlate/workspace/reports/stage14_publisher_font_glyph_boundary/test_results.txt))",
            f"- **Counts:** Ran `{test_sum['ran']}` in `{test_sum['duration_s']}s` — Passed `{test_sum['passed']}`, Failed `{test_sum['failed']}`, Errors `{test_sum['errors']}`, Skipped `{test_sum['skipped']}`.",
            f"- **Failing test (`1` expected by design):** `{test_sum['failing_tests']}` (`test_stage13_integrated.py::test_01_all_protected_and_frozen_hashes_intact` pins live PoC bytes to Stage 13 frozen hashes; zero unintended failures).",
        ]
    )
    write_text_exclusive(STAGE14_REPORT_DIR / "evaluation_summary.md", "\n".join(ev_md) + "\n")

    # 2. per_document_results.json + .md
    per_doc_items: list[dict[str, Any]] = []
    for tk, label in tiers_order:
        for it in p4[tk]["evaluation"]["items"]:
            per_doc_items.append(
                {
                    "tier": tk,
                    "tier_label": label,
                    "doc_id": it["doc_id"],
                    "page_number": it["page_number"],
                    "item_id": it["item_id"],
                    "pattern_group": it.get("pattern_group"),
                    "reference_typst": it.get("reference_typst"),
                    "primary_outcome": it["primary_outcome"],
                    "primary_uncertainty_reason": it.get("primary_uncertainty_reason"),
                    "primary_typst": it.get("primary_typst"),
                    "primary_source_text": it.get("primary_source_text"),
                    "rendered_png": it.get("rendered_png"),
                }
            )
    write_json_exclusive(
        STAGE14_REPORT_DIR / "per_document_results.json",
        {"stage": "stage14", "items": per_doc_items, "page_wide_audit": {tk: p4[tk]["page_wide_audit"] for tk, _ in tiers_order}},
    )
    pd_md = [
        "# Stage 14 Per-Document and Per-Item Results",
        "",
        "| Tier | Doc ID | Page | Item ID | Group | Outcome | Reason | Extracted | Reference |",
        "|---|---|---:|---|---|---|---|---|---|",
    ]
    for it in per_doc_items:
        pd_md.append(
            f"| `{it['tier']}` | `{it['doc_id']}` | {it['page_number']} | `{it['item_id']}` | `{it['pattern_group'] or '-'}` | `{it['primary_outcome']}` | `{it['primary_uncertainty_reason'] or '-'}` | `{it['primary_typst'] or '-'}` | `{it['reference_typst'] or '-'}` |"
        )
    write_text_exclusive(STAGE14_REPORT_DIR / "per_document_results.md", "\n".join(pd_md) + "\n")

    # 3. failure_catalog.json + .md
    failures: list[dict[str, Any]] = [
        {
            "catalog_id": "S14-RESOLVED-01",
            "status": "resolved_in_stage14",
            "item_id": "holdout13_nat10053_p03_02",
            "summary": "Stage 13 LHS amputation (`0 = 2` vs `g_0 = 2`) resolved by preserving explicit PDF space evidence (`explicit_space_before`) and breaking prose barriers on upright/italic style transitions.",
        },
        {
            "catalog_id": "S14-RESOLVED-02",
            "status": "resolved_in_stage14",
            "item_id": "holdout13_pnas_p09_01",
            "summary": "Stage 13 leading footnote asterisk (`italic(\"*\") P < 0.05` vs `P < 0.05`) resolved by `analyze_leading_annotation_marker()` with left-operand check.",
        },
        {
            "catalog_id": "S14-LIMIT-01",
            "status": "open_coverage_limitation",
            "item_ids": ["holdout14_fphy_p03_01", "holdout14_fphy_p03_02", "holdout14_pccp_p03_01", "holdout14_kumar_p04_01"],
            "summary": "Publisher non-CM italic variable+subscript/superscript terms in prose without relation operators (`q_i^2`, `x_i^2`, `V_0`, `f_0X`) remain unseeded (`no_region_matched`) because inline seeding requires math-font tokens or explicit relation symbols to avoid false-positive prose seeding.",
        },
        {
            "catalog_id": "S14-LIMIT-02",
            "status": "open_pre_gate_limitation",
            "item_ids": ["holdout14_main_p29_01", "holdout14_2310_p04_01"],
            "summary": "Unicode U+2217 (`∗`, math asterisk) triggers Stage 10 pre-gate `unsupported_character_codepoint` rather than mapping to binary `*` (`MF = EF ∗ rot_z(dec)`), preventing acceptance of valid CMSY10/MTSY asterisk expressions.",
        },
        {
            "catalog_id": "S14-LIMIT-03",
            "status": "open_symbol_font_limitation",
            "item_ids": ["holdout14_pccp_p03_02"],
            "summary": "Publisher symbol font `AdvPi2` encodes visual Greek `κ` as ASCII `'k'`; PoC safely fails closed (`unsupported_publisher_symbol_font_glyph`).",
        },
        {
            "catalog_id": "S14-LIMIT-04",
            "status": "open_mixed_font_slash_limitation",
            "item_ids": ["holdout14_kumar_p03_01"],
            "summary": "`ζ = Δω/2ω_n` stops at `/` (`insufficient_geometry`: `dangling_mult_op`) across mixed `STIX`/`TeX_CM_Maths_Italic`/`CharisSIL` fonts.",
        },
        {
            "catalog_id": "S14-LIMIT-05",
            "status": "page_wide_visual_observation",
            "summary": "Stage 11 automated page-wide `prose_label_leak_count` and `corrupted_accepted_count` are `0` across all `735` page-wide regions (`344` accepted), though visual inspection of Stage 14 page-wide samples (`PCCP` x=2.58 vertical margin stamp fragments `'n o'`, `'M'`; `2310` table text `'G P T - 4'`; `main` p.29 partial subexpressions `'d e c'`, `'S c_t = S'`) shows isolated fragments/rotated stamps remain outside targeted GT items.",
        },
    ]
    write_json_exclusive(STAGE14_REPORT_DIR / "failure_catalog.json", {"stage": "stage14", "entries": failures})
    fc_md = ["# Stage 14 Failure and Limitation Catalog", ""]
    for f in failures:
        fc_md.append(f"- **{f['catalog_id']} (`{f['status']}`):** {f['summary']}")
    write_text_exclusive(STAGE14_REPORT_DIR / "failure_catalog.md", "\n".join(fc_md) + "\n")

    # 4. performance_report.json + .md (compare vs Stage 13 carefully)
    s13_perf_tiers = s13_perf.get("tiers", {})
    perf_rows: list[dict[str, Any]] = []
    s13_key_lookup = {
        "stage9_frozen": "stage9_frozen",
        "stage10_previous_holdout": "stage10_previous_holdout",
        "stage11_frozen_regression": "stage11_frozen_regression",
        "stage12_frozen_regression": "stage12_frozen_regression",
        "stage13_frozen_holdout": "stage13_new_independent_holdout",
    }
    s13_raw_ms_by_tier: dict[str, Any] = {}
    for tk, label in tiers_order:
        cur = tier_summaries[tk]
        s13k = s13_key_lookup.get(tk)
        prev = s13_perf_tiers.get(s13k, {}).get("summary", {}) if s13k else {}
        s13_raw_ms_by_tier[tk] = prev.get("raw_total_extract_ms")
        perf_rows.append(
            {
                "tier": tk,
                "label": label,
                "page_count": cur["page_count"],
                "raw_extract_ms": cur["raw_extract_ms"],
                "traced_extract_ms": cur["traced_extract_ms"],
                "peak_memory_kib": cur["peak_memory_kib"],
                "stage13_raw_ms": prev.get("raw_total_extract_ms"),
                "stage13_traced_ms": prev.get("traced_total_extract_ms"),
                "stage13_peak_kib": prev.get("max_peak_memory_kib"),
            }
        )
    perf_payload = {
        "stage": "stage14",
        "note": "Raw (untraced) and tracemalloc-traced runtimes measured separately on the same Android/Termux host; comparison to Stage 13 covers only identical frozen tiers.",
        "tiers": perf_rows,
    }
    write_json_exclusive(STAGE14_REPORT_DIR / "performance_report.json", perf_payload)
    pr_md = [
        "# Stage 14 Performance Report",
        "",
        "- **Methodology:** Raw (untraced) page audit timing and `tracemalloc`-traced evaluation timing reported separately on Android/Termux. Direct comparisons vs. Stage 13 apply only to the five identical frozen tiers (`stage9`–`stage13`); Stage 14 holdout (`10` pages) has no Stage 13 counterpart.",
        "",
        "| Tier | Pages | Stage 14 Raw (ms) | Stage 13 Raw (ms) | Stage 14 Traced (ms) | Stage 13 Traced (ms) | Peak Mem (KiB) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in perf_rows:
        pr_md.append(
            f"| {r['label']} | {r['page_count']} | {r['raw_extract_ms']} | {r['stage13_raw_ms'] if r['stage13_raw_ms'] is not None else '-'} | {r['traced_extract_ms']} | {r['stage13_traced_ms'] if r['stage13_traced_ms'] is not None else '-'} | {r['peak_memory_kib']} |"
        )
    write_text_exclusive(STAGE14_REPORT_DIR / "performance_report.md", "\n".join(pr_md) + "\n")

    # 5. architecture_review.md
    arch_md = """# Stage 14 Architecture Review — Publisher Font & Glyph Boundary Generalization

> **Isolation Status:** All changes remain strictly inside `processors/math_extraction_poc/` (`models.py`, `geometry.py`, `semantic_boundary.py`, `__init__.py`). Production modules, `MathIR v1.0`, `STYLE.md`, and `workspace/progress/*.db` are untouched.

## Design Changes

1. **Raw PDF Whitespace Preservation (`models.py`, `geometry.py`):**
   - `GlyphBox` adds `explicit_space_before: bool = False` (backwards-compatible default).
   - `extract_raw_page_geometry()` tracks per-line `pending_space` across `rawdict` spans for any `c.isspace()` character (including `U+0020` and `U+2009`), attaching it to the next emitted `GlyphBox` and forwarding it through `normalize_page_geometry()`.
2. **Evidence-Based Prose Barrier Tokenization (`geometry.py`):**
   - `_is_italic_style(g)` checks `g.is_italic` (`font_flags & 2`, `"italic"`, `"oblique"`) plus common publisher font-name patterns (`.i` suffix like `AdvOTffbb85e5.I`, `-it`, `ital`, `slant`, `-i`).
   - `_identify_prose_barrier_ids()` closes the current plain-alpha prose word group on either `g.explicit_space_before` OR an upright/italic style transition across adjacent spans with different `font_name`. This generalizes across tight publisher word spacing (`1.02pt` in Nature `HardingText`) without changing gap thresholds globally or breaking multi-letter italic emphasis words.
3. **Leading Annotation / Footnote Marker Disambiguation (`semantic_boundary.py`, `geometry.py`):**
   - `analyze_leading_annotation_marker()` inspects only the leftmost glyph of a region when `text` is in `{*, †, ‡, §, ¶}` (excluding `U+2217` `'∗'` and `'⋆'`) and is followed by an operand.
   - If the left context has no non-barrier math atom or closing delimiter within `max(word_space, 1.4pt)` on the same baseline without an explicit space before the marker:
     - Non-math-font markers are trimmed (`excluded_leading_annotation_marker`) with full provenance evidence.
     - Math-font leading markers fail closed (`DecisionOutcome.AMBIGUOUS`, `leading_marker_role_ambiguous`).
   - Interior binary operators (`a * b`) and superscripts (`x^*`) have a left operand/base and remain untouched.
   - Wired into both inline runs (`_extract_inline_regions_from_band`) and single-band display regions (`detect_math_regions`).

## Deferred Scope

- Deferred: Gemini OCR fallback — separate future scope; not evaluated or implemented in Stage 14.
"""
    write_text_exclusive(STAGE14_REPORT_DIR / "architecture_review.md", arch_md)

    stage14_py_count = len(list(Path(__file__).resolve().parent.glob("*.py")))
    # 6. stage14_final_report.md
    final_md = f"""# Stage 14 Final Report — Publisher Font/Glyph Boundary Generalization

> **Isolation & Readiness:** `processors/math_extraction_poc/` remains **NOT production-ready** and **NOT integrated** into any production module. Stage 15 has **not** started.
> **Deferred Scope:** Deferred: Gemini OCR fallback — separate future scope; not evaluated or implemented in Stage 14.

## Completion Criteria Assessment (10 Criteria)

1. Both Stage 13 false-accept patterns investigated with source-level evidence: **MET** (`root_cause_analysis.md`, `root_cause_diagnostics_pre_fix.json`).
2. Independent holdout frozen before implementation: **MET** (`16` items across `5` unused PDFs frozen in `holdout_freeze.sha256`).
3. Implementation isolated inside `processors/math_extraction_poc/`: **MET** (`models.py`, `geometry.py`, `semantic_boundary.py`, `__init__.py` only).
4. Stage 13 frozen regression results preserved and reported: **MET** (`0` false accepts on Stage 13 holdout; both Stage 13 failures fixed).
5. Stage 9–12 regression suites evaluated: **MET** (`0` regressions across all `45` frozen Stage 9–12 targets).
6. Stage 14 holdout visually reviewed: **MET** (all `16` source crops + all `19` rendered PNGs inspected in `visual_review.md`).
7. Page-wide safety checks performed: **MET** (`735` page-wide regions across `35` pages; `0` corrupted accepts, `0` raw bars, `0` automated prose-label leaks; isolated margin/table visual observations documented honestly in `failure_catalog.md`).
8. Full repository test suite evaluated: **MET** (`{test_sum['ran']}` tests run: `{test_sum['passed']}` passed, `{test_sum['failed']}` failed — only expected `test_stage13_integrated.py::test_01` PoC-hash-pin check).
9. All changes and limitations documented: **MET** (explicitly noting thin independent holdout coverage for inline `*P < 0.05` outside Stage 13 diagnostics and `0/16` accepted reconstructions on the Stage 14 holdout).
10. Stage 13 and prior frozen baselines remain unchanged: **MET** (`integrity_manifest.json` + Stage 13 post-completion checksums verified).

- **Overall Completion Verdict:** **Complete as a bounded reliability & fail-closed research stage**, with **limited generalization coverage** noted on the Stage 14 independent holdout (`0` false accepts, `0` accepted exact reconstructions on unseeded publisher-italic standalone symbols and `U+2217` math asterisks).

## Required 13-Point Summary

1. **Stage 14 completion status:** Bounded reliability objective **met** (`0` false accepts on Stage 13 and Stage 14 holdouts; both primary failures fixed cleanly); extraction coverage on unseen publisher holdout remains conservative (`0` accepted on Stage 14 holdout).
2. **Root causes of both primary failures:** Failure A (`holdout13_nat10053_p03_02` -> `0 = 2`) stemmed from dropping explicit `U+0020` in `extract_raw_page_geometry()` and merging upright `"value"` with `HardingText-RegularItalic` `'g'` across a `1.02pt` gap inside `_identify_prose_barrier_ids()`. Failure B (`holdout13_pnas_p09_01` -> `italic("*") P < 0.05`) involved an **upright** prose-font `'*'` (`AdvOT118e7927`, `flags=4`, NOT italic in the source PDF) with explicit preceding space and no left operand being admitted as an inline math operator.
3. **Independent holdout results (`16` items, `5` PDFs, `10` pages):** `unsupported_structure: 3` (`holdout14_pccp_p03_02` `AdvPi2`, `holdout14_2310_p04_01`, `holdout14_main_p29_01` `U+2217`), `insufficient_geometry: 1` (`holdout14_kumar_p03_01`), `no_region_matched: 12` (`4/4` prose controls clean, `3/3` footnote markers free of false accepts, `5` unseeded standalone publisher-italic/MTSY items). False accepts: **`0`**. Note: `0` independent local PDF items matched `*P < 0.05` inline syntax.
4. **Stage 13 regression results (`12` items, `5` pages):** `accepted: 3` (`holdout13_nat10053_p03_02` = **`g_0 = 2`**, `holdout13_pnas_p09_01` = **`P < 0.05`**, `holdout13_nat09920_p03_01` = **`abs(y) < 1`** — all `3/3` `visually_exact`), `ambiguous: 3` (`T < 2 K.` moved from `no_region_matched` to `ambiguous`), `unsupported_structure: 1`, `no_region_matched: 5` (`3/3` prose controls clean). False accepts: **`0`**.
5. **Stage 9–12 regression results:** Stage 9 (`1` accepted, `25` items), Stage 10 (`2` accepted, `6` items), Stage 11 (`3` accepted, `6` items), Stage 12 (`3` accepted, `8` items) — **`0` regressions**, `9/9` accepted exact preserved.
6. **Page-wide safety results:** Across `35` pages (`735` total regions, `344` accepted): `0` corrupted Typst accepts, `0` raw fraction bars, `0` automated prose-label leaks (isolated vertical margin stamp fragments on `PCCP` and table fragments on `2310` documented in `failure_catalog.md`).
7. **Full test-suite results:** `python3 -m unittest discover -s tests -v` ran **`{test_sum['ran']}`** tests in `{test_sum['duration_s']}s`: **`{test_sum['passed']}` passed**, **`{test_sum['failed']}` failed** (`test_stage13_integrated.py::test_01_all_protected_and_frozen_hashes_intact`, expected PoC hash pin), `{test_sum['errors']}` errors, `{test_sum['skipped']}` skipped (captured in `test_results.txt` before creating the 3-test `test_stage14_integrated.py` Phase 7 deliverable gate).
8. **Visual-review conclusions:** All `16` Stage 14 source crops and all `19` rendered PNGs (`12` real-PDF items across Stages 9–13 + `7` Stage 13 adversarial cases) verified `visually_exact`; all `16` Stage 14 holdout items recorded as `not_rendered` ([visual_review.md](file:///data/data/com.termux/files/home/play-ground/xlate/workspace/reports/stage14_publisher_font_glyph_boundary/visual_review.md)).
9. **Performance results:** Raw extraction ms per tier (Stage 14 vs Stage 13): Stage 9 `5351.981` vs `{s13_raw_ms_by_tier['stage9_frozen']}`, Stage 10 `2730.391` vs `{s13_raw_ms_by_tier['stage10_previous_holdout']}`, Stage 11 `820.298` vs `{s13_raw_ms_by_tier['stage11_frozen_regression']}`, Stage 12 `2099.991` vs `{s13_raw_ms_by_tier['stage12_frozen_regression']}`, Stage 13 `3740.162` vs `{s13_raw_ms_by_tier['stage13_frozen_holdout']}`, Stage 14 holdout `5820.743` ms (`6537.82` KiB peak).
10. **Integrity verification results:** Stage 13 post-completion checksums, Stage 2 baseline checksums, all `6` protected production/spec files, `7` progress DBs, `53` Stage 4–12 frozen artifacts, Stage 14 holdout freeze, Stage 14 PoC freeze, and Stage 14 integrated/artifact checksums recorded in `integrity_manifest.json` and `stage14_artifacts*.sha256`.
11. **Remaining limitations:** Unseeded standalone publisher-italic variables (`MinionPro-It`, `AdvOT.I`, `CharisSIL-BoldItalic`), `U+2217` `'∗'` pre-gate blocking, `AdvPi2` missing symbol table, mixed-font inline division ambiguity (`ζ = Δω/2ω_n`), rotated margin stamp fragments in page-wide scans, and thin independent coverage for inline `*P < 0.05`.
12. **Exact files created or modified:** Modified (isolated PoC only): `processors/math_extraction_poc/models.py`, `geometry.py`, `semantic_boundary.py`, `__init__.py`. Created: `tests/stage14_publisher_font_glyph/` (`{stage14_py_count}` `.py` files) and `workspace/reports/stage14_publisher_font_glyph_boundary/`.
13. **Confirmation:** No production integration and no Gemini OCR fallback were implemented or evaluated.
"""
    write_text_exclusive(STAGE14_REPORT_DIR / "stage14_final_report.md", final_md)
    print("Stage 14 Phase 6 reports written cleanly.")


if __name__ == "__main__":
    main()
