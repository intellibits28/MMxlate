"""Phase 0 pre-fix diagnostics for holdout12_2511_p25_01 and Stage 9-12 semantic-boundary leaks."""

from __future__ import annotations

import datetime as dt
import json
import statistics
from pathlib import Path
from typing import Any

import pymupdf as fitz

from processors.math_extraction_poc import DecisionOutcome, extract_math_from_page
from processors.math_extraction_poc.geometry import extract_raw_page_geometry, normalize_page_geometry
from processors.math_ir import math_ir_to_json
from tests.stage13_semantic_boundary.harness import STAGE13_REPORT_DIR


def _dump_line_context(norm_glyphs: list[Any], bbox: tuple[float, float, float, float]) -> dict[str, Any]:
    rx0, ry0, rx1, ry1 = bbox
    same_line = [
        g
        for g in norm_glyphs
        if g.y1 >= ry0 - 3.5 and g.y0 <= ry1 + 3.5 and g.text and not g.text.isspace()
    ]
    same_line.sort(key=lambda g: (g.x0, g.cy))
    word_gaps: list[float] = []
    fs = statistics.median(g.font_size for g in same_line) if same_line else 10.0
    for i in range(1, len(same_line)):
        if abs(same_line[i].baseline_y - same_line[i - 1].baseline_y) <= 0.35 * fs:
            gap = same_line[i].x0 - same_line[i - 1].x1
            if 0.18 * fs <= gap <= 0.85 * fs:
                word_gaps.append(round(float(gap), 3))

    nearby = [g for g in same_line if g.x1 >= rx0 - 65.0 and g.x0 <= rx1 + 95.0]
    glyph_records: list[dict[str, Any]] = []
    for i, g in enumerate(nearby):
        prev_gap = (
            round(float(g.x0 - nearby[i - 1].x1), 3)
            if i > 0 and abs(g.baseline_y - nearby[i - 1].baseline_y) <= 3.0
            else None
        )
        glyph_records.append(
            {
                "glyph_id": g.glyph_id,
                "text": g.text,
                "font_name": g.font_name,
                "font_flags": int(g.font_flags),
                "is_italic": bool(g.is_italic),
                "is_math_font": bool(g.is_math_font),
                "font_size": round(float(g.font_size), 3),
                "baseline_y": round(float(g.baseline_y), 3),
                "bbox": [round(float(v), 3) for v in g.bbox],
                "gap_from_prev_pt": prev_gap,
            }
        )
    return {
        "line_text": "".join(g.text for g in same_line),
        "nearby_text": "".join(g.text for g in nearby),
        "line_word_gaps_pt": word_gaps,
        "median_word_gap_pt": round(float(statistics.median(word_gaps)), 3) if word_gaps else None,
        "nearby_glyphs": glyph_records,
    }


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
                "validation_status": d.validation_status,
                "evidence": d.evidence,
            }
            for d in reg.decisions
        ],
    }


def main() -> None:
    targets = [
        ("holdout12_2511_p25_01", "/sdcard/Download/2511.14590v1.pdf", 25, "abs(z) < 15 m"),
        ("p196_p04_b_dot", "/sdcard/Download/p196.pdf", 4, 'b italic(".")'),
        ("springer_p03_T_300K", "/sdcard/Download/s42005-022-00881-8.pdf", 3, "(T approx 300 K)"),
        ("springer_p06_eq3_dot", "/sdcard/Download/s42005-022-00881-8.pdf", 6, 'Eq'),
        ("elias_p02_google_2020", "/sdcard/Download/20200331_Elias2020_ISPRS_Annals_fin_download.pdf", 2, "G o o g l e"),
        ("plos_p05_st_colon", "/sdcard/Download/pcbi.1011916.pdf", 5, 's italic(":")'),
        ("plos_p06_grams_colon", "/sdcard/Download/pcbi.1011916.pdf", 6, "g r a m s"),
    ]

    cache: dict[tuple[str, int], tuple[Any, Any]] = {}
    cases: dict[str, Any] = {}
    for cid, pdf_path, pno, needle in targets:
        key = (pdf_path, pno)
        if key not in cache:
            with fitz.open(pdf_path) as doc:
                page = doc[pno - 1]
                raw_g, raw_l, info = extract_raw_page_geometry(page, page_number=pno)
                norm = normalize_page_geometry(
                    raw_g,
                    raw_l,
                    page_number=pno,
                    rotation=info["rotation"],
                    mediabox=info["mediabox"],
                    cropbox=info["cropbox"],
                    page_rect=info["page_rect"],
                )
                res = extract_math_from_page(page, page_number=pno)
            cache[key] = (norm, res)
        norm, res = cache[key]
        matched = [
            r
            for r in res.regions
            if r.outcome == DecisionOutcome.ACCEPTED.value and r.typst_output and needle in r.typst_output
        ]
        entries = []
        for reg in matched:
            entries.append(
                {
                    "region": _serialize_region(reg),
                    "line_context": _dump_line_context(list(norm.glyphs), reg.bbox),
                }
            )
        cases[cid] = {
            "pdf_path": pdf_path,
            "page_number": pno,
            "body_font_size": round(float(norm.metadata.body_font_size), 3),
            "column_gutter_x": norm.metadata.column_gutter_x,
            "matched_count": len(entries),
            "matches": entries,
        }

    out = {
        "phase": "phase0_pre_fix_semantic_boundary_diagnostics",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "cases": cases,
    }
    STAGE13_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = STAGE13_REPORT_DIR / "semantic_boundary_diagnostics_pre_fix.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {k: {"matched": v["matched_count"], "first_typst": v["matches"][0]["region"]["typst_output"] if v["matches"] else None} for k, v in cases.items()}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
