"""Phase 4 & 5 one-shot evaluation runner on frozen Stage 12 PoC (never tune against Stage 12 holdout)."""

from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path
from typing import Any

import pymupdf as fitz

from processors.math_extraction_poc import (
    DecisionOutcome,
    GlyphBox,
    NormalizedPageGeometry,
    PageGeometryMetadata,
    VectorLine,
    extract_math_from_normalized_page,
    extract_math_from_page,
)
from tests.stage10_reliability.harness import (
    STAGE9_REPORT_DIR,
    STAGE10_REPORT_DIR,
    compile_typst_to_png,
    is_corrupted_typst,
    run_dataset_evaluation,
)
from tests.stage11_fidelity.harness import STAGE11_HOLDOUT_DIR
from tests.stage11_fidelity.run_phase6_eval import _audit_pages_for_tier, _enrich_source_crops
from tests.stage12_geometry_isolation.harness import STAGE12_HOLDOUT_DIR, STAGE12_REPORT_DIR


def _g(
    gid: str,
    text: str,
    x0: float,
    y0: float,
    *,
    w: float = 6.0,
    fs: float = 10.0,
    font_name: str = "CMR10",
    baseline_y: float | None = None,
) -> GlyphBox:
    base = baseline_y if baseline_y is not None else (y0 + fs * 0.80)
    return GlyphBox(
        glyph_id=gid,
        text=text,
        bbox=(x0, y0, x0 + w, y0 + fs),
        baseline_y=base,
        font_size=fs,
        font_name=font_name,
        page_number=1,
        source_text=text,
    )


def _word(prefix: str, word: str, x0: float, y0: float, *, fs: float = 10.0, font_name: str = "NimbusRomNo9L-Regu", step: float = 5.2) -> list[GlyphBox]:
    return [
        _g(f"{prefix}_{i}", ch, x0 + i * step, y0, w=step - 0.5, fs=fs, font_name=font_name)
        for i, ch in enumerate(word)
    ]


def _bar(lid: str, x0: float, y: float, x1: float) -> VectorLine:
    return VectorLine(line_id=lid, bbox=(x0, y, x1, y), stroke_width=0.5, page_number=1, orientation="horizontal")


def _render_adversarial_samples(adv_dir: Path) -> list[dict[str, Any]]:
    meta = PageGeometryMetadata(
        page_number=1,
        rotation=0,
        mediabox=(0.0, 0.0, 612.0, 792.0),
        cropbox=(0.0, 0.0, 612.0, 792.0),
        page_rect=(0.0, 0.0, 612.0, 792.0),
        cropbox_offset=(0.0, 0.0),
        normalized_angle=0,
        body_font_size=10.0,
    )

    # Case 1: Fraction below inline equation (N_alpha = 10 above alpha + pi/(4 N_alpha))
    y_top, y_bot = 100.0, 112.0
    g1 = (
        _word("u", "used", 40.0, y_top)
        + [_g("n1", "N", 70.0, y_top, w=7.5, font_name="CMMI10"), _g("a1", "α", 78.0, y_top + 3.8, w=5.2, fs=7.0, font_name="CMMI7"), _g("eq1", "=", 86.0, y_top, w=7.0, font_name="CMR10"), _g("d1", "1", 96.0, y_top, w=5.0, font_name="CMR10"), _g("d0", "0", 101.0, y_top, w=5.0, font_name="CMR10")]
        + _word("in1", "our", 110.0, y_top)
        + _word("in2", "tests", 130.0, y_top)
        + _word("th", "the", 40.0, y_bot)
        + [_g("al2", "α", 60.0, y_bot, w=6.0, font_name="CMMI10"), _g("pl2", "+", 68.0, y_bot, w=7.0, font_name="CMR10"), _g("pi2", "π", 85.0, y_bot - 2.0, w=5.0, fs=7.0, font_name="CMMI7"), _g("f4", "4", 81.0, y_bot + 6.0, w=4.5, fs=7.0, font_name="CMR7"), _g("fN", "N", 86.0, y_bot + 6.0, w=6.0, fs=7.0, font_name="CMMI7"), _g("fa", "α", 92.5, y_bot + 8.5, w=4.5, fs=5.0, font_name="CMMI5")]
        + _word("is2", "is", 102.0, y_bot)
    )
    l1 = [_bar("b1", 80.5, y_bot + 5.5, 97.5)]
    r1 = extract_math_from_normalized_page(NormalizedPageGeometry(metadata=meta, glyphs=tuple(g1), vector_lines=tuple(l1)))

    # Case 2: Circled numeral below inline equation (gamma = 2.2 above labeled 1)
    g2 = (
        _word("p0", "with", 40.0, y_top)
        + [_g("gam", "γ", 65.0, y_top, w=5.2, font_name="CMMI10", baseline_y=107.8), _g("eq", "=", 74.0, y_top, w=7.5, font_name="CMR10", baseline_y=107.8), _g("d2a", "2", 85.0, y_top, w=5.0, font_name="CMR10", baseline_y=107.8), _g("dot", ".", 90.0, y_top, w=2.8, font_name="CMMI10", baseline_y=107.8), _g("d2b", "2", 92.8, y_top, w=5.0, font_name="CMR10", baseline_y=107.8)]
        + _word("p1", "is", 102.0, y_top)
        + _word("b1", "labeled", 40.0, y_bot)
        + [_g("circ1", "1", 87.0, y_bot + 1.5, w=4.0, fs=7.97, font_name="NimbusRomNo9L-Regu", baseline_y=119.5)]
        + _word("b2", "represents", 98.0, y_bot)
    )
    r2 = extract_math_from_normalized_page(NormalizedPageGeometry(metadata=meta, glyphs=tuple(g2), vector_lines=()))

    # Case 3: Stacked display fractions (a/b and c/d)
    g3 = [
        _g("a", "a", 100.0, 100.0, font_name="CMMI10"),
        _g("b", "b", 100.0, 113.0, font_name="CMMI10"),
        _g("c", "c", 100.0, 134.0, font_name="CMMI10"),
        _g("d", "d", 100.0, 147.0, font_name="CMMI10"),
    ]
    l3 = [_bar("b_top", 98.0, 111.5, 108.0), _bar("b_bot", 98.0, 145.5, 108.0)]
    r3 = extract_math_from_normalized_page(NormalizedPageGeometry(metadata=meta, glyphs=tuple(g3), vector_lines=tuple(l3)))

    # Case 4: Display fraction y = (x + 1)/(x - 1)
    g4 = [
        _g("y", "y", 70.0, 107.0, font_name="CMMI10"),
        _g("eq", "=", 80.0, 107.0, font_name="CMR10"),
        _g("nx", "x", 94.0, 100.0, font_name="CMMI10"),
        _g("np", "+", 102.0, 100.0, font_name="CMR10"),
        _g("n1", "1", 110.0, 100.0, font_name="CMR10"),
        _g("dx", "x", 94.0, 116.0, font_name="CMMI10"),
        _g("dm", "-", 102.0, 116.0, font_name="CMR10"),
        _g("d1", "1", 110.0, 116.0, font_name="CMR10"),
    ]
    l4 = [_bar("bf", 92.0, 112.0, 118.0)]
    r4 = extract_math_from_normalized_page(NormalizedPageGeometry(metadata=meta, glyphs=tuple(g4), vector_lines=tuple(l4)))

    samples: list[tuple[str, str, str]] = [
        ("adv_frac_below_N_alpha", "N_alpha = 10", next(r.typst_output or "" for r in r1.regions if r.outcome == DecisionOutcome.ACCEPTED.value and r.typst_output == "N_alpha = 10")),
        ("adv_frac_below_inline_cosine_term", "alpha + frac(pi, 4 N_alpha)", next(r.typst_output or "" for r in r1.regions if r.outcome == DecisionOutcome.ACCEPTED.value and "frac" in (r.typst_output or ""))),
        ("adv_circled_num_below_gamma", "gamma = 2.2", next(r.typst_output or "" for r in r2.regions if r.outcome == DecisionOutcome.ACCEPTED.value)),
        ("adv_stacked_frac_1", "frac(a, b)", next(r.typst_output or "" for r in r3.regions if r.outcome == DecisionOutcome.ACCEPTED.value and (r.typst_output or "") == "frac(a, b)")),
        ("adv_stacked_frac_2", "frac(c, d)", next(r.typst_output or "" for r in r3.regions if r.outcome == DecisionOutcome.ACCEPTED.value and (r.typst_output or "") == "frac(c, d)")),
        ("adv_display_frac_y", "y = frac(x + 1, x - 1)", next(r.typst_output or "" for r in r4.regions if r.outcome == DecisionOutcome.ACCEPTED.value)),
    ]

    rendered: list[dict[str, Any]] = []
    for case_id, expected, typst_out in samples:
        out_png = adv_dir / f"{case_id}.png"
        ok, ms, err = compile_typst_to_png(typst_out, out_png)
        rendered.append(
            {
                "case_id": case_id,
                "expected_typst": expected,
                "observed_typst": typst_out,
                "compile_ok": ok,
                "compile_ms": round(ms, 3),
                "compile_err": err,
                "rendered_png": str(out_png) if ok else None,
            }
        )
    return rendered


def main() -> None:
    vis_root = STAGE12_REPORT_DIR / "visual_review"
    s9_manifest = STAGE9_REPORT_DIR / "dataset_manifest.json"
    s9_gt = STAGE9_REPORT_DIR / "ground_truth.json"
    s10_manifest = STAGE10_REPORT_DIR / "holdout" / "holdout_manifest.json"
    s10_gt = STAGE10_REPORT_DIR / "holdout" / "holdout_ground_truth.json"
    s11_manifest = STAGE11_HOLDOUT_DIR / "holdout_manifest.json"
    s11_gt = STAGE11_HOLDOUT_DIR / "holdout_ground_truth.json"
    s12_manifest = STAGE12_HOLDOUT_DIR / "holdout_manifest.json"
    s12_gt = STAGE12_HOLDOUT_DIR / "holdout_ground_truth.json"

    s9_eval = run_dataset_evaluation(s9_manifest, s9_gt, rendered_dir=vis_root / "stage9_regression", render_accepted=True)
    _enrich_source_crops(s9_eval, s9_gt, STAGE9_REPORT_DIR / "source_crops")
    s9_audit = _audit_pages_for_tier(s9_manifest)

    s10_eval = run_dataset_evaluation(s10_manifest, s10_gt, rendered_dir=vis_root / "stage10_regression", render_accepted=True)
    _enrich_source_crops(s10_eval, s10_gt, STAGE10_REPORT_DIR / "holdout" / "source_crops")
    s10_audit = _audit_pages_for_tier(s10_manifest)

    s11_eval = run_dataset_evaluation(s11_manifest, s11_gt, rendered_dir=vis_root / "stage11_regression", render_accepted=True)
    _enrich_source_crops(s11_eval, s11_gt, STAGE11_HOLDOUT_DIR / "source_crops")
    s11_audit = _audit_pages_for_tier(s11_manifest)

    s12_eval = run_dataset_evaluation(s12_manifest, s12_gt, rendered_dir=vis_root / "stage12_holdout", render_accepted=True)
    _enrich_source_crops(s12_eval, s12_gt, STAGE12_HOLDOUT_DIR / "source_crops")
    s12_audit = _audit_pages_for_tier(s12_manifest)

    adv_renders = _render_adversarial_samples(vis_root / "stage12_adversarial")

    payload = {
        "phase": "phase4_raw_eval",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "stage9_frozen": {"evaluation": s9_eval, "page_wide_audit": s9_audit},
        "stage10_previous_holdout": {"evaluation": s10_eval, "page_wide_audit": s10_audit},
        "stage11_frozen_regression": {"evaluation": s11_eval, "page_wide_audit": s11_audit},
        "stage12_new_independent_holdout": {"evaluation": s12_eval, "page_wide_audit": s12_audit},
        "stage12_adversarial_renders": adv_renders,
    }
    (STAGE12_REPORT_DIR / "phase4_raw_eval.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    summary = {
        "tiers": {
            k: {
                "summary": payload[k]["evaluation"]["summary"],
                "page_wide": {
                    ak: av
                    for ak, av in payload[k]["page_wide_audit"].items()
                    if ak in ("total_regions", "total_accepted_regions", "corrupted_accepted_count", "raw_bar_accepted_count", "prose_label_leak_count")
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
                    }
                    for it in payload[k]["evaluation"]["items"]
                ],
            }
            for k in ("stage9_frozen", "stage10_previous_holdout", "stage11_frozen_regression", "stage12_new_independent_holdout")
        },
        "adversarial_renders": adv_renders,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
