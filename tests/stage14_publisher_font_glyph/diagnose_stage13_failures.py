"""Stage 14 Phase 1: read-only root-cause trace for the two Stage 13 false accepts (no PoC changes)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pymupdf as fitz

from processors.math_extraction_poc.builder import extract_math_from_page
from processors.math_extraction_poc.geometry import (
    _cluster_horizontal_bands,
    _identify_prose_barrier_ids,
    extract_raw_page_geometry,
    normalize_page_geometry,
)
from tests.stage14_publisher_font_glyph.harness import STAGE13_HOLDOUT_DIR, STAGE14_REPORT_DIR, write_json_exclusive

CASES = (
    ("holdout13_nat10053_p03_02", "/sdcard/Download/s41586-025-10053-7.pdf", 3),
    ("holdout13_pnas_p09_01", "/sdcard/Download/PNAS-2015-Block.pdf", 9),
)


def _r(v: float) -> float:
    return round(float(v), 2)


def trace_case(item: dict[str, Any], pdf: str, pno: int) -> dict[str, Any]:
    x0, y0, x1, y1 = item["source_bbox"]
    doc = fitz.open(pdf)
    page = doc[pno - 1]
    out: dict[str, Any] = {
        "item_id": item["item_id"],
        "pdf": pdf,
        "page": pno,
        "source_bbox": item["source_bbox"],
        "reference_typst": item["reference_typst"],
        "page_rotation": int(page.rotation),
        "page_fonts": [list(map(str, f)) for f in page.get_fonts(full=True)],
        "rawdict_spans": [],
    }
    for blk in page.get_text("rawdict")["blocks"]:
        if blk.get("type") != 0:
            continue
        for ln in blk["lines"]:
            lb = ln["bbox"]
            if lb[3] < y0 - 3 or lb[1] > y1 + 3:
                continue
            for sp in ln["spans"]:
                sb = sp["bbox"]
                if sb[2] < x0 - 40 or sb[0] > x1 + 40:
                    continue
                chars = [
                    {
                        "c": ch["c"],
                        "codepoint": f"U+{ord(ch['c']):04X}",
                        "origin": [_r(v) for v in ch["origin"]],
                        "bbox": [_r(v) for v in ch["bbox"]],
                    }
                    for ch in sp["chars"]
                    if ch["bbox"][2] >= x0 - 25 and ch["bbox"][0] <= x1 + 25
                ]
                out["rawdict_spans"].append(
                    {"font": sp["font"], "size": _r(sp["size"]), "flags": sp["flags"], "bbox": [_r(v) for v in sb], "chars": chars}
                )

    raw_g, raw_l, info = extract_raw_page_geometry(page, page_number=pno)
    norm = normalize_page_geometry(
        raw_g, raw_l, page_number=pno, rotation=info["rotation"],
        mediabox=info["mediabox"], cropbox=info["cropbox"], page_rect=info["page_rect"],
    )
    near = sorted(
        (g for g in norm.glyphs if g.bbox[2] >= x0 - 45 and g.bbox[0] <= x1 + 45 and g.bbox[3] >= y0 - 4 and g.bbox[1] <= y1 + 4),
        key=lambda g: (round(g.baseline_y, 0), g.bbox[0]),
    )
    body = norm.metadata.body_font_size
    bands = _cluster_horizontal_bands(list(norm.glyphs), body)
    band_barriers: dict[str, list[str]] = {}
    gl_rows = []
    prev = None
    for g in near:
        gap = None if prev is None or abs(g.baseline_y - prev.baseline_y) > 5 else _r(g.bbox[0] - prev.bbox[2])
        gl_rows.append(
            {
                "id": g.glyph_id, "text": g.text, "font": g.font_name, "size": _r(g.font_size),
                "flags": g.font_flags, "baseline": _r(g.baseline_y), "bbox": [_r(v) for v in g.bbox],
                "gap_to_prev": gap, "is_math_font": bool(g.is_math_font),
            }
        )
        prev = g
    near_ids = {g.glyph_id for g in near}
    for bi, band in enumerate(bands):
        if any(g.glyph_id in near_ids for g in band):
            bs = sorted(band, key=lambda g: g.x0)
            fs = max(1.0, sorted(g.font_size for g in bs)[len(bs) // 2])
            ids = _identify_prose_barrier_ids(bs, fs)
            band_barriers[f"band_{bi}"] = [f"{g.glyph_id}:{g.text}" for g in bs if g.glyph_id in ids and g.glyph_id in near_ids]
    out["normalized_glyphs_near_bbox"] = gl_rows
    out["prose_barrier_glyphs_near_bbox_by_band"] = band_barriers

    res = extract_math_from_page(page, page_number=pno)
    regions = []
    for r in res.regions:
        rb = r.bbox
        if rb[2] >= x0 - 10 and rb[0] <= x1 + 10 and rb[3] >= y0 - 5 and rb[1] <= y1 + 5:
            regions.append(
                {
                    "region_id": r.region_id, "outcome": r.outcome, "typst": r.typst_output,
                    "bbox": [_r(v) for v in rb], "source_text": r.source_text, "is_inline": r.is_inline,
                    "uncertainty_reason": r.uncertainty_reason,
                    "decisions": [
                        {"type": d.candidate_type, "outcome": d.outcome, "reason": d.uncertainty_reason,
                         "evidence": json.loads(json.dumps(d.evidence, default=str))}
                        for d in r.decisions
                    ],
                }
            )
    out["matched_regions"] = regions
    doc.close()
    return out


def main() -> None:
    gt = json.loads((STAGE13_HOLDOUT_DIR / "holdout_ground_truth.json").read_text(encoding="utf-8"))
    items = gt["items"] if isinstance(gt, dict) and "items" in gt else gt
    gt_map = {it["item_id"]: it for it in items}
    payload = {"stage": "stage14_phase1_pre_fix_diagnostics", "cases": [trace_case(gt_map[i], p, n) for i, p, n in CASES]}
    write_json_exclusive(STAGE14_REPORT_DIR / "root_cause_diagnostics_pre_fix.json", payload)
    for c in payload["cases"]:
        print(c["item_id"], [(r["outcome"], r["typst"], r["source_text"]) for r in c["matched_regions"]])
        print("  barriers:", c["prose_barrier_glyphs_near_bbox_by_band"])


if __name__ == "__main__":
    main()
