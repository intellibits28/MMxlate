"""Phase 4 one-shot evaluation runner on frozen Stage 13 PoC across all 5 real-world tiers + adversarial renders."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from processors.math_extraction_poc import (
    DecisionOutcome,
    GlyphBox,
    NormalizedPageGeometry,
    PageGeometryMetadata,
    extract_math_from_normalized_page,
)
from tests.stage10_reliability.harness import (
    STAGE9_REPORT_DIR,
    STAGE10_REPORT_DIR,
    compile_typst_to_png,
    run_dataset_evaluation,
)
from tests.stage11_fidelity.harness import STAGE11_HOLDOUT_DIR
from tests.stage11_fidelity.run_phase6_eval import _audit_pages_for_tier, _enrich_source_crops
from tests.stage12_geometry_isolation.harness import STAGE12_HOLDOUT_DIR
from tests.stage13_semantic_boundary.harness import STAGE13_HOLDOUT_DIR, STAGE13_REPORT_DIR


def _meta() -> PageGeometryMetadata:
    return PageGeometryMetadata(
        page_number=1,
        rotation=0,
        mediabox=(0.0, 0.0, 612.0, 792.0),
        cropbox=(0.0, 0.0, 612.0, 792.0),
        page_rect=(0.0, 0.0, 612.0, 792.0),
        cropbox_offset=(0.0, 0.0),
        normalized_angle=0,
        body_font_size=10.0,
    )


def _g(
    gid: str,
    text: str,
    x0: float,
    y0: float,
    *,
    w: float = 5.5,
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


def _word(prefix: str, word: str, x0: float, y0: float, *, font_name: str = "CMR10", step: float = 5.0) -> list[GlyphBox]:
    return [_g(f"{prefix}_{i}", ch, x0 + i * step, y0, w=step - 0.5, font_name=font_name) for i, ch in enumerate(word)]


def _render_adversarial_samples(adv_dir: Path) -> list[dict[str, Any]]:
    adv_dir.mkdir(parents=True, exist_ok=True)
    y = 100.0
    m = _meta()

    r1 = extract_math_from_normalized_page(
        NormalizedPageGeometry(
            metadata=m,
            glyphs=tuple(
                _word("p1", "within", 40.0, y)
                + [
                    _g("b1", "|", 73.5, y, w=2.8, font_name="CMSY10"),
                    _g("z", "z", 76.5, y, w=4.6, font_name="CMMI10"),
                    _g("b2", "|", 81.5, y, w=2.8, font_name="CMSY10"),
                    _g("lt", "<", 88.0, y, w=7.5, font_name="CMMI10"),
                    _g("d1", "1", 99.2, y, w=5.0, font_name="CMR10"),
                    _g("d5", "5", 104.2, y, w=5.0, font_name="CMR10"),
                    _g("um", "m", 113.1, y, w=8.0, font_name="CMR10"),
                    _g("com", ",", 121.1, y, w=2.8, font_name="CMR10"),
                ]
                + _word("p2", "surpassing", 128.0, y)
            ),
            vector_lines=(),
        )
    )
    r2 = extract_math_from_normalized_page(
        NormalizedPageGeometry(
            metadata=m,
            glyphs=(
                _g("m", "m", 50.0, y, w=8.0, font_name="CMMI10"),
                _g("eq", "=", 61.0, y, w=7.0, font_name="CMR10"),
                _g("d5", "5", 71.0, y, w=5.0, font_name="CMR10"),
            ),
            vector_lines=(),
        )
    )
    r3 = extract_math_from_normalized_page(
        NormalizedPageGeometry(
            metadata=m,
            glyphs=(
                _g("E", "E", 50.0, y, w=6.8, font_name="CMMI10"),
                _g("eq", "=", 60.0, y, w=7.0, font_name="CMR10"),
                _g("m", "m", 70.0, y, w=8.0, font_name="CMMI10"),
                _g("c", "c", 78.6, y, w=4.5, font_name="CMMI10"),
                _g("sq", "2", 83.2, y - 2.5, w=3.8, fs=7.0, font_name="CMR7", baseline_y=y + 5.0),
            ),
            vector_lines=(),
        )
    )
    r4 = extract_math_from_normalized_page(
        NormalizedPageGeometry(
            metadata=m,
            glyphs=tuple(
                _word("f1", "so", 40.0, y)
                + [
                    _g("f", "f", 56.0, y, w=5.0, font_name="CMMI10"),
                    _g("lp", "(", 61.2, y, w=3.2, font_name="CMR10"),
                    _g("x", "x", 64.5, y, w=5.5, font_name="CMMI10"),
                    _g("rp", ")", 70.1, y, w=3.2, font_name="CMR10"),
                    _g("eq", "=", 76.0, y, w=7.0, font_name="CMR10"),
                    _g("z", "0", 86.0, y, w=5.0, font_name="CMR10"),
                    _g("dot", ".", 91.0, y, w=2.5, font_name="CMMI10"),
                ]
                + _word("f2", "Next", 98.0, y)
            ),
            vector_lines=(),
        )
    )
    r5 = extract_math_from_normalized_page(
        NormalizedPageGeometry(
            metadata=m,
            glyphs=(
                _g("x", "x", 50.0, y, font_name="CMMI10"),
                _g("e1", "=", 58.5, y, w=7.0, font_name="CMR10"),
                _g("n2", "2", 68.5, y, w=5.0, font_name="CMR10"),
                _g("yy", "y", 98.0, y, font_name="CMMI10"),
                _g("e2", "=", 106.5, y, w=7.0, font_name="CMR10"),
                _g("n3", "3", 116.5, y, w=5.0, font_name="CMR10"),
            ),
            vector_lines=(),
        )
    )
    r6 = extract_math_from_normalized_page(
        NormalizedPageGeometry(
            metadata=m,
            glyphs=tuple(
                _word("fn", "sin", 50.0, y, font_name="CMR10", step=4.8)
                + [
                    _g("lp", "(", 64.5, y, w=3.2, font_name="CMR10"),
                    _g("x", "x", 67.8, y, w=5.5, font_name="CMMI10"),
                    _g("rp", ")", 73.4, y, w=3.2, font_name="CMR10"),
                    _g("eq", "=", 79.5, y, w=7.0, font_name="CMR10"),
                    _g("z", "0", 89.5, y, w=5.0, font_name="CMR10"),
                ]
            ),
            vector_lines=(),
        )
    )

    samples = [
        ("adv13_inline_ext_unit_excluded", "abs(z) < 15", next(r.typst_output or "" for r in r1.regions if r.outcome == DecisionOutcome.ACCEPTED.value)),
        ("adv13_var_m_eq_5", "m = 5", next(r.typst_output or "" for r in r2.regions if r.outcome == DecisionOutcome.ACCEPTED.value)),
        ("adv13_var_E_eq_mc2", "E = m c^2", next(r.typst_output or "" for r in r3.regions if r.outcome == DecisionOutcome.ACCEPTED.value)),
        ("adv13_punct_dot_trimmed", "f(x) = 0", next(r.typst_output or "" for r in r4.regions if r.outcome == DecisionOutcome.ACCEPTED.value)),
        ("adv13_split_eq_1", "x = 2", next(r.typst_output or "" for r in r5.regions if r.outcome == DecisionOutcome.ACCEPTED.value and r.typst_output == "x = 2")),
        ("adv13_split_eq_2", "y = 3", next(r.typst_output or "" for r in r5.regions if r.outcome == DecisionOutcome.ACCEPTED.value and r.typst_output == "y = 3")),
        ("adv13_upright_sin", 'op("sin")(x) = 0', next(r.typst_output or "" for r in r6.regions if r.outcome == DecisionOutcome.ACCEPTED.value)),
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
    vis_root = STAGE13_REPORT_DIR / "visual_review"
    tier_configs = (
        ("stage9_frozen", "stage9_regression", STAGE9_REPORT_DIR / "dataset_manifest.json", STAGE9_REPORT_DIR / "ground_truth.json", STAGE9_REPORT_DIR / "source_crops"),
        ("stage10_previous_holdout", "stage10_regression", STAGE10_REPORT_DIR / "holdout" / "holdout_manifest.json", STAGE10_REPORT_DIR / "holdout" / "holdout_ground_truth.json", STAGE10_REPORT_DIR / "holdout" / "source_crops"),
        ("stage11_frozen_regression", "stage11_regression", STAGE11_HOLDOUT_DIR / "holdout_manifest.json", STAGE11_HOLDOUT_DIR / "holdout_ground_truth.json", STAGE11_HOLDOUT_DIR / "source_crops"),
        ("stage12_frozen_regression", "stage12_regression", STAGE12_HOLDOUT_DIR / "holdout_manifest.json", STAGE12_HOLDOUT_DIR / "holdout_ground_truth.json", STAGE12_HOLDOUT_DIR / "source_crops"),
        ("stage13_new_independent_holdout", "stage13_holdout", STAGE13_HOLDOUT_DIR / "holdout_manifest.json", STAGE13_HOLDOUT_DIR / "holdout_ground_truth.json", STAGE13_HOLDOUT_DIR / "source_crops"),
    )

    payload: dict[str, Any] = {
        "phase": "phase4_raw_eval",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    for raw_key, vis_dir, m_path, gt_path, crop_dir in tier_configs:
        ev = run_dataset_evaluation(m_path, gt_path, rendered_dir=vis_root / vis_dir, render_accepted=True)
        _enrich_source_crops(ev, gt_path, crop_dir)
        pa = _audit_pages_for_tier(m_path)
        payload[raw_key] = {"evaluation": ev, "page_wide_audit": pa}

    payload["stage13_adversarial_renders"] = _render_adversarial_samples(vis_root / "stage13_adversarial")
    (STAGE13_REPORT_DIR / "phase4_raw_eval.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    compact = {
        "tiers": {
            rk: {
                "summary": payload[rk]["evaluation"]["summary"],
                "raw_extract_ms": round(sum(p["raw_extract_ms"] for p in payload[rk]["page_wide_audit"]["pages"]), 3),
                "page_wide_accepted": payload[rk]["page_wide_audit"]["total_accepted_regions"],
                "page_wide_total": payload[rk]["page_wide_audit"]["total_regions"],
                "corrupted": payload[rk]["page_wide_audit"]["corrupted_accepted_count"],
                "raw_bars": payload[rk]["page_wide_audit"]["raw_bar_accepted_count"],
                "prose_leaks": payload[rk]["page_wide_audit"]["prose_label_leak_count"],
                "items": [
                    {
                        "item_id": it["item_id"],
                        "expected": it.get("expected_outcome"),
                        "outcome": it["primary_outcome"],
                        "reason": it.get("primary_uncertainty_reason"),
                        "typst": it.get("primary_typst"),
                        "ref": it.get("reference_typst"),
                        "png": it.get("rendered_png"),
                    }
                    for it in payload[rk]["evaluation"]["items"]
                ],
            }
            for rk, _, _, _, _ in tier_configs
        },
        "adversarial_renders": payload["stage13_adversarial_renders"],
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
