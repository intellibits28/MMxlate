"""Phase 1 pre-fix diagnostic capture for Stage 11 Failures A and B."""

from __future__ import annotations

import datetime as dt
import json
import statistics
from pathlib import Path
from typing import Any

import pymupdf as fitz

from processors.math_extraction_poc import extract_math_from_page
from processors.math_extraction_poc.geometry import (
    _cluster_horizontal_bands,
    _is_prose_band,
    extract_raw_page_geometry,
    normalize_page_geometry,
)
from processors.math_ir import math_ir_to_json
from tests.stage12_geometry_isolation.harness import STAGE12_REPORT_DIR


def _band_info(bands: list[list[Any]], body_sz: float) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for bi, b in enumerate(bands):
        b_sorted = sorted(b, key=lambda g: g.x0)
        out.append(
            {
                "band_index": bi,
                "is_prose": _is_prose_band(b_sorted, body_sz),
                "band_baseline_y": round(float(statistics.median(g.baseline_y for g in b_sorted)), 3),
                "band_font_size": round(float(statistics.median(g.font_size for g in b_sorted)), 3),
                "bbox": [
                    round(min(g.x0 for g in b_sorted), 2),
                    round(min(g.y0 for g in b_sorted), 2),
                    round(max(g.x1 for g in b_sorted), 2),
                    round(max(g.y1 for g in b_sorted), 2),
                ],
                "glyphs": [
                    {
                        "glyph_id": g.glyph_id,
                        "text": g.text,
                        "font_name": g.font_name,
                        "font_size": round(float(g.font_size), 3),
                        "bbox": [round(float(x), 3) for x in g.bbox],
                        "baseline_y": round(float(g.baseline_y), 3),
                        "cy": round(float(g.cy), 3),
                    }
                    for g in b_sorted
                ],
            }
        )
    return out


def _serialize_region(reg: Any) -> dict[str, Any]:
    return {
        "region_id": reg.region_id,
        "is_inline": reg.is_inline,
        "bbox": [round(float(x), 3) for x in reg.bbox],
        "outcome": reg.outcome,
        "uncertainty_reason": reg.uncertainty_reason,
        "source_text": reg.source_text,
        "typst_output": reg.typst_output,
        "ast_json": math_ir_to_json(reg.expression) if reg.expression is not None else None,
        "decisions": [
            {
                "decision_id": d.decision_id,
                "candidate_type": d.candidate_type,
                "outcome": d.outcome,
                "uncertainty_reason": d.uncertainty_reason,
                "evidence": d.evidence,
                "source_glyph_ids": list(d.source_glyph_ids),
            }
            for d in reg.decisions
        ],
    }


def run_diagnostics() -> dict[str, Any]:
    pdf_path = Path("/sdcard/Download/p196.pdf")
    with fitz.open(str(pdf_path)) as doc:
        page = doc[3]
        gs, ls, info = extract_raw_page_geometry(page, page_number=4)
        norm = normalize_page_geometry(gs, ls, page_number=4, **info)
        res = extract_math_from_page(page, page_number=4)

    body_sz = norm.metadata.body_font_size
    gutter_x = norm.metadata.column_gutter_x or 0.0
    col1_glyphs = [g for g in norm.glyphs if g.cx > gutter_x]
    bands = _cluster_horizontal_bands(col1_glyphs, body_sz)
    all_band_rows = _band_info(bands, body_sz)

    case_a_bands = [b for b in all_band_rows if b["band_index"] in (18, 19, 20, 21)]
    case_b_bands = [b for b in all_band_rows if b["band_index"] in (28, 29, 30)]

    case_a_bars = [
        {
            "line_id": vl.line_id,
            "orientation": vl.orientation,
            "bbox": [round(float(x), 3) for x in vl.bbox],
            "cy": round(float(vl.cy), 3),
        }
        for vl in norm.vector_lines
        if vl.cx > gutter_x and 500.0 <= vl.cy <= 550.0 and vl.orientation == "horizontal"
    ]

    reg_a = next(r for r in res.regions if r.region_id == "p4_c1_reg005")
    reg_a_bonus = next(r for r in res.regions if r.region_id == "p4_c1_reg007")
    reg_b = next(r for r in res.regions if r.region_id == "p4_c1_reg018")

    payload = {
        "phase": "phase1_pre_fix_diagnostics",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_pdf": str(pdf_path),
        "page_number": 4,
        "page_metadata": {
            "body_font_size": round(float(body_sz), 3),
            "column_gutter_x": round(float(gutter_x), 3),
            "column_count": norm.metadata.column_count,
        },
        "failure_a_holdout11_p196_p04_01": {
            "source_crop": "workspace/reports/stage11_fidelity_expansion/holdout_stage11/source_crops/holdout11_p196_p04_01.png",
            "expected_typst": "N_alpha = 10",
            "observed_region": _serialize_region(reg_a),
            "adjacent_band20_flattened_region": _serialize_region(reg_a_bonus),
            "nearby_horizontal_bars": case_a_bars,
            "bands_18_to_21": case_a_bands,
            "exact_geometry_findings": {
                "target_band_index": 19,
                "target_band_baseline_y": 522.91,
                "target_band_y_range": [515.12, 525.92],
                "target_band_by1_plus_055_fs": round(525.92 + 0.55 * 9.963, 3),
                "stolen_glyph_id": "p4_g02447",
                "stolen_glyph_text": "π",
                "stolen_glyph_font": "CMMI7",
                "stolen_glyph_size": 6.97,
                "stolen_glyph_bbox": [430.19, 525.49, 434.85, 532.46],
                "stolen_glyph_baseline_y": 530.94,
                "stolen_glyph_owner_band": 20,
                "stolen_glyph_owner_bar": "p4_vl0012 at y=532.37 x=[424.98, 440.31]",
                "false_attachment_anchor_x0_eq_p4_g02404": 428.61,
                "false_attachment_dx": round(430.19 - 428.61, 3),
                "stolen_glyph_above_frac_bar_dy": round(532.37 - 530.94, 3),
            },
        },
        "failure_b_holdout11_p196_p04_02": {
            "source_crop": "workspace/reports/stage11_fidelity_expansion/holdout_stage11/source_crops/holdout11_p196_p04_02.png",
            "expected_typst": "gamma = 2.2",
            "observed_region": _serialize_region(reg_b),
            "bands_28_to_30": case_b_bands,
            "exact_geometry_findings": {
                "target_band_index": 28,
                "target_band_baseline_y": 607.56,
                "target_band_y_range": [599.78, 609.97],
                "target_band_by1_plus_055_fs": round(609.97 + 0.55 * 9.963, 3),
                "stolen_glyph_id": "p4_g02795",
                "stolen_glyph_text": "1",
                "stolen_glyph_font": "NimbusRomNo9L-Regu",
                "stolen_glyph_size": 7.97,
                "stolen_glyph_bbox": [491.82, 613.47, 495.80, 621.44],
                "stolen_glyph_baseline_y": 619.52,
                "stolen_glyph_owner_band": 29,
                "stolen_glyph_owner_band_baseline": 619.52,
                "false_attachment_anchor_digit2": "p4_g02746 at x0=489.48, base=607.56",
                "builder_coalesce_failure": "Ordered by x0: '2'(489.48), '1'(491.82), '.'(494.46), '2'(497.23). '1' broke adjacency between '2' and '.' so '.' could not coalesce into '2.2'.",
                "builder_false_superscript_trigger": "delta_base = 619.52 - 607.56 = +11.96 (+1.20*fs) relative to Band 28 dot '.' (607.56), so dot '.' had dy_base = 11.96 >= 0.34 * 7.97 over smaller digit '1', creating 1^(italic('.') 2) with zero upper dy_base limit.",
            },
        },
    }
    out_path = STAGE12_REPORT_DIR / "geometry_diagnostics.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


if __name__ == "__main__":
    d = run_diagnostics()
    print(
        json.dumps(
            {
                "failure_a_observed": d["failure_a_holdout11_p196_p04_01"]["observed_region"]["typst_output"],
                "failure_a_bonus": d["failure_a_holdout11_p196_p04_01"]["adjacent_band20_flattened_region"]["typst_output"],
                "failure_b_observed": d["failure_b_holdout11_p196_p04_02"]["observed_region"]["typst_output"],
            },
            indent=2,
        )
    )
