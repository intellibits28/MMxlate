"""Isolated Stage 9 runner for real-world PDF manifest, baseline evaluation, and comparison."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any

import pymupdf as fitz

from exporters.pdf_exporter import DEFAULT_VERIFIED_OVERRIDE_REGISTRY
from parsers.pdf import PDFParser
from processors.math_extraction_poc.builder import extract_math_from_page
from processors.math_ir import math_ir_to_json, validate_math_ir


REPORT_ROOT = Path("workspace/reports/stage9_real_world_validation")

DATASET_SPECS: tuple[dict[str, Any], ...] = (
    {
        "doc_id": "doc_mc_2018",
        "title": "The Matrix Calculus You Need For Deep Learning",
        "authors_or_publisher": "Terence Parr and Jeremy Howard",
        "source_identifier": "https://arxiv.org/abs/1802.01528 (arXiv:1802.01528v3; local prior baseline PDF)",
        "access_or_license": "Open-access arXiv preprint",
        "local_path": "/storage/emulated/0/Download/The Matrix Calculus You Need For Deep Learning.pdf",
        "layout_type": "single_column_latex_cm",
        "selected_pages": [8, 10],
    },
    {
        "doc_id": "doc_arxiv_2602",
        "title": "Sycophantic Chatbots Cause Delusional Spiraling, Even in Ideal Bayesians",
        "authors_or_publisher": "Kartik Chandra, Max Kleiman-Weiner, Jonathan Ragan-Kelley, Joshua B. Tenenbaum",
        "source_identifier": "https://arxiv.org/abs/2602.19141 (arXiv:2602.19141v1)",
        "access_or_license": "Open-access arXiv preprint",
        "local_path": "/sdcard/Download/2602.19141v1.pdf",
        "layout_type": "two_column_stix_times",
        "selected_pages": [3, 5],
    },
    {
        "doc_id": "doc_springer_s42005",
        "title": "An open quantum systems approach to proton tunnelling in DNA",
        "authors_or_publisher": "Louie Slocombe, Marco Sacchi, Jim Al-Khalili (Communications Physics, Springer Nature)",
        "source_identifier": "https://doi.org/10.1038/s42005-022-00881-8",
        "access_or_license": "Open-access CC-BY article (Nature / Springer)",
        "local_path": "/sdcard/Download/s42005-022-00881-8.pdf",
        "layout_type": "two_column_springer_custom_fonts",
        "selected_pages": [3, 6],
    },
    {
        "doc_id": "doc_plos_pcbi",
        "title": "AI-Aristotle: A physics-informed framework for systems biology gray-box identification",
        "authors_or_publisher": "Nazanin Ahmadi Daryakenari et al. (PLOS Computational Biology)",
        "source_identifier": "https://doi.org/10.1371/journal.pcbi.1011916",
        "access_or_license": "Open-access CC-BY article (PLOS)",
        "local_path": "/sdcard/Download/pcbi.1011916.pdf",
        "layout_type": "publisher_arbortext_minion_custom_pi",
        "selected_pages": [5, 6],
    },
    {
        "doc_id": "doc_gdocs_15ai",
        "title": "15 AI Algorithms (Burmese / English Educational Notes)",
        "authors_or_publisher": "Local educational PDF generated via Google Docs / Skia PDF",
        "source_identifier": "Local Google Docs PDF (/sdcard/Download/15-AI-Algorithms.pdf)",
        "access_or_license": "Local educational reference document",
        "local_path": "/sdcard/Download/15-AI-Algorithms.pdf",
        "layout_type": "ordinary_sans_myanmar_cambria_math",
        "selected_pages": [5, 14],
    },
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_manifest_phase(report_root: Path = REPORT_ROOT) -> dict[str, Any]:
    """Build dataset_manifest.json and render selected original PDF pages for visual ground truth."""
    pages_dir = report_root / "source_crops" / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    documents: list[dict[str, Any]] = []

    for spec in DATASET_SPECS:
        p = Path(spec["local_path"])
        if not p.exists():
            raise FileNotFoundError(f"Missing real-world PDF: {p}")
        st = p.stat()
        mtime_iso = dt.datetime.fromtimestamp(st.st_mtime, tz=dt.timezone.utc).isoformat()
        sha256 = _sha256_file(p)

        with fitz.open(str(p)) as doc:
            meta = dict(doc.metadata or {})
            page_count = len(doc)
            selected_page_info: list[dict[str, Any]] = []
            all_fonts: dict[str, str] = {}
            for pno in spec["selected_pages"]:
                pg = doc[pno - 1]
                page_fonts = []
                for f in pg.get_fonts(full=True):
                    fname = str(f[3] or f[4] or "")
                    ftype = str(f[2] or "")
                    all_fonts[fname] = ftype
                    page_fonts.append({"name": fname, "type": ftype, "encoding": str(f[5] or "")})

                png_path = pages_dir / f"{spec['doc_id']}_p{pno:02d}.png"
                pix = pg.get_pixmap(dpi=150, alpha=False)
                pix.save(str(png_path))

                selected_page_info.append(
                    {
                        "page_number": pno,
                        "rendered_page_png": str(png_path),
                        "rotation": int(pg.rotation or 0),
                        "mediabox": [round(float(v), 3) for v in pg.mediabox],
                        "cropbox": [round(float(v), 3) for v in pg.cropbox],
                        "page_rect": [round(float(v), 3) for v in pg.rect],
                        "glyph_count_estimate": sum(
                            len(sp.get("chars") or [])
                            for blk in pg.get_text("rawdict").get("blocks", [])
                            if blk.get("type") == 0
                            for ln in blk.get("lines", [])
                            for sp in ln.get("spans", [])
                        ),
                        "image_count": len(pg.get_images()),
                        "fonts_on_page": sorted(page_fonts, key=lambda x: x["name"]),
                    }
                )

        documents.append(
            {
                "doc_id": spec["doc_id"],
                "title": spec["title"],
                "authors_or_publisher": spec["authors_or_publisher"],
                "source_identifier": spec["source_identifier"],
                "access_or_license": spec["access_or_license"],
                "local_filename": p.name,
                "local_path": str(p),
                "retrieval_or_mtime_utc": mtime_iso,
                "file_size_bytes": st.st_size,
                "sha256": sha256,
                "page_count": page_count,
                "layout_type": spec["layout_type"],
                "pdf_metadata": meta,
                "selected_pages": selected_page_info,
                "embedded_fonts_on_selected_pages": [
                    {"name": k, "type": v} for k, v in sorted(all_fonts.items())
                ],
            }
        )

    manifest = {
        "stage": "stage9_real_world_validation",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "document_count": len(documents),
        "total_selected_pages": sum(len(d["selected_pages"]) for d in documents),
        "documents": documents,
    }
    manifest_path = report_root / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def render_ground_truth_crops(report_root: Path = REPORT_ROOT) -> list[str]:
    """Crop PNG reference regions for every item in ground_truth.json."""
    gt_path = report_root / "ground_truth.json"
    gt_data = json.loads(gt_path.read_text(encoding="utf-8"))
    manifest = json.loads((report_root / "dataset_manifest.json").read_text(encoding="utf-8"))
    doc_map = {d["doc_id"]: Path(d["local_path"]) for d in manifest["documents"]}
    crops_dir = report_root / "source_crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    open_docs: dict[str, fitz.Document] = {}
    try:
        for item in gt_data["items"]:
            doc_id = item["doc_id"]
            if doc_id not in open_docs:
                open_docs[doc_id] = fitz.open(str(doc_map[doc_id]))
            pg = open_docs[doc_id][item["page_number"] - 1]
            bb = item["source_bbox"]
            pad = 4.0
            clip = fitz.Rect(
                max(pg.rect.x0, bb[0] - pad),
                max(pg.rect.y0, bb[1] - pad),
                min(pg.rect.x1, bb[2] + pad),
                min(pg.rect.y1, bb[3] + pad),
            )
            out_png = Path(item["source_crop_path"])
            out_png.parent.mkdir(parents=True, exist_ok=True)
            pg.get_pixmap(dpi=220, clip=clip, alpha=False).save(str(out_png))
            written.append(str(out_png))
    finally:
        for d in open_docs.values():
            d.close()
    return written


def _rect_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, area_a + area_b - inter)


def _rect_overlap_min(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / min(area_a, area_b)


def run_evaluate_phase(report_root: Path = REPORT_ROOT) -> dict[str, Any]:
    """Run unmodified Stage 8 PoC, unmodified production PDFParser, and Typst rendering."""
    manifest = json.loads((report_root / "dataset_manifest.json").read_text(encoding="utf-8"))
    gt_data = json.loads((report_root / "ground_truth.json").read_text(encoding="utf-8"))
    rendered_dir = report_root / "rendered_outputs"
    rendered_dir.mkdir(parents=True, exist_ok=True)
    typst_bin = shutil.which("typst")

    gt_by_page: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for item in gt_data["items"]:
        gt_by_page.setdefault((item["doc_id"], int(item["page_number"])), []).append(item)

    prod_parser = PDFParser()
    mc_override_by_id = {
        e.block_id: e.override_id
        for e in DEFAULT_VERIFIED_OVERRIDE_REGISTRY.entries
        if e.doc_ids and any("v3" in d or "v2" in d for d in e.doc_ids)
    }

    page_runs: list[dict[str, Any]] = []
    item_traces: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for doc_info in manifest["documents"]:
            doc_id = doc_info["doc_id"]
            pdf_path = Path(doc_info["local_path"])
            with fitz.open(str(pdf_path)) as doc:
                for pinfo in doc_info["selected_pages"]:
                    pno = int(pinfo["page_number"])
                    page = doc[pno - 1]

                    # 1. Stage 8 Unmodified Extraction + Memory/Timing
                    tracemalloc.start()
                    t_ext0 = time.perf_counter()
                    stage8_res = extract_math_from_page(page, page_number=pno)
                    extract_ms = (time.perf_counter() - t_ext0) * 1000.0
                    _, peak_bytes = tracemalloc.get_traced_memory()
                    tracemalloc.stop()

                    # 2. Unmodified Production PDFParser on temporary 1-page extract
                    single_pdf = td_p / f"{doc_id}_p{pno:02d}.pdf"
                    with fitz.open() as tmp_doc:
                        tmp_doc.insert_pdf(doc, from_page=pno - 1, to_page=pno - 1)
                        tmp_doc.save(str(single_pdf))
                    t_prod0 = time.perf_counter()
                    prod_ir = prod_parser.extract(str(single_pdf), td_p / f"prod_{doc_id}_p{pno:02d}", ocr_mode="off")
                    prod_ms = (time.perf_counter() - t_prod0) * 1000.0

                    prod_blocks = [
                        {
                            "block_id": b.block_id,
                            "block_type": b.block_type,
                            "bbox": (b.formatting or {}).get("bbox"),
                            "source_text": b.source_text,
                            "math_mode": (b.formatting or {}).get("math_mode"),
                            "math_status": (b.formatting or {}).get("math_status"),
                            "math_typst": (b.formatting or {}).get("math_typst"),
                            "inline_math": [
                                {
                                    "token": im.get("token"),
                                    "fallback_text": im.get("fallback_text"),
                                    "typst": im.get("typst"),
                                    "math_status": im.get("math_status"),
                                }
                                for im in ((b.formatting or {}).get("inline_math") or [])
                            ],
                        }
                        for b in prod_ir.blocks
                        if b.block_type in ("equation", "table", "paragraph", "list")
                    ]

                    region_summaries = []
                    for reg in stage8_res.regions:
                        region_summaries.append(
                            {
                                "region_id": reg.region_id,
                                "bbox": [round(float(x), 2) for x in reg.bbox],
                                "is_inline": reg.is_inline,
                                "column_index": reg.column_index,
                                "outcome": reg.outcome,
                                "uncertainty_reason": reg.uncertainty_reason,
                                "source_text": reg.source_text,
                                "typst_output": reg.typst_output,
                                "root_node_type": type(reg.expression.root).__name__ if reg.expression else None,
                                "decision_count": len(reg.decisions),
                                "decisions_summary": [
                                    {
                                        "candidate_type": d.candidate_type,
                                        "outcome": d.outcome,
                                        "uncertainty_reason": d.uncertainty_reason,
                                        "evidence": d.evidence,
                                    }
                                    for d in reg.decisions
                                ],
                            }
                        )

                    # Match ground-truth items on this page against overlapping Stage 8 regions & Prod blocks
                    page_typst_ms = 0.0
                    for gt_item in gt_by_page.get((doc_id, pno), []):
                        gt_bb = tuple(float(v) for v in gt_item["source_bbox"])
                        overlapping_regs = []
                        for reg in stage8_res.regions:
                            ov_min = _rect_overlap_min(gt_bb, reg.bbox)
                            iou = _rect_iou(gt_bb, reg.bbox)
                            if ov_min >= 0.15 or iou >= 0.08:
                                overlapping_regs.append((ov_min + iou, reg))
                        overlapping_regs.sort(key=lambda pair: pair[0], reverse=True)
                        matched_regs = [pair[1] for pair in overlapping_regs]

                        # Match production parser blocks by bbox overlap
                        overlapping_prod = []
                        for pb in prod_blocks:
                            pbb = pb.get("bbox")
                            if pbb and len(pbb) == 4:
                                ov_min = _rect_overlap_min(gt_bb, tuple(float(x) for x in pbb))
                                if ov_min >= 0.15:
                                    overlapping_prod.append(pb)

                        rendered_png_path = None
                        typst_compile_ok = None
                        typst_compile_err = None
                        typst_ms_item = 0.0
                        json_roundtrip_ok = None

                        primary_reg = matched_regs[0] if matched_regs else None
                        if primary_reg is not None and primary_reg.expression is not None and primary_reg.typst_output:
                            val_errs = validate_math_ir(primary_reg.expression, strict=False)
                            j_str = math_ir_to_json(primary_reg.expression)
                            json_roundtrip_ok = (len(val_errs) == 0 and len(j_str) > 0)
                            if typst_bin:
                                typ_file = td_p / f"{gt_item['item_id']}.typ"
                                out_pdf = td_p / f"{gt_item['item_id']}.pdf"
                                typ_file.write_text(
                                    "#set page(width: auto, height: auto, margin: 12pt)\n"
                                    "#set text(size: 12pt)\n"
                                    f"$ {primary_reg.typst_output} $\n",
                                    encoding="utf-8",
                                )
                                tc0 = time.perf_counter()
                                proc = subprocess.run(
                                    [typst_bin, "compile", str(typ_file), str(out_pdf)],
                                    capture_output=True,
                                    text=True,
                                )
                                typst_ms_item = (time.perf_counter() - tc0) * 1000.0
                                page_typst_ms += typst_ms_item
                                typst_compile_ok = (proc.returncode == 0)
                                if proc.returncode == 0 and out_pdf.exists():
                                    out_png = rendered_dir / f"{gt_item['item_id']}.png"
                                    with fitz.open(str(out_pdf)) as rdoc:
                                        rdoc[0].get_pixmap(dpi=220, alpha=False).save(str(out_png))
                                    rendered_png_path = str(out_png)
                                else:
                                    typst_compile_err = proc.stderr.strip()

                        item_traces.append(
                            {
                                "item_id": gt_item["item_id"],
                                "doc_id": doc_id,
                                "page_number": pno,
                                "source_bbox": list(gt_bb),
                                "source_crop_path": gt_item["source_crop_path"],
                                "matched_stage8_regions": [
                                    {
                                        "region_id": r.region_id,
                                        "bbox": [round(float(x), 2) for x in r.bbox],
                                        "is_inline": r.is_inline,
                                        "outcome": r.outcome,
                                        "uncertainty_reason": r.uncertainty_reason,
                                        "source_text": r.source_text,
                                        "typst_output": r.typst_output,
                                        "root_node_type": type(r.expression.root).__name__ if r.expression else None,
                                        "decisions": [
                                            {
                                                "candidate_type": d.candidate_type,
                                                "outcome": d.outcome,
                                                "uncertainty_reason": d.uncertainty_reason,
                                                "evidence": d.evidence,
                                            }
                                            for d in r.decisions
                                        ],
                                    }
                                    for r in matched_regs
                                ],
                                "matched_prod_blocks": overlapping_prod,
                                "json_roundtrip_ok": json_roundtrip_ok,
                                "typst_compile_ok": typst_compile_ok,
                                "typst_compile_ms": round(typst_ms_item, 3),
                                "typst_compile_err": typst_compile_err,
                                "rendered_output_png": rendered_png_path,
                            }
                        )

                    outcome_counts: dict[str, int] = {}
                    for reg in stage8_res.regions:
                        outcome_counts[reg.outcome] = outcome_counts.get(reg.outcome, 0) + 1

                    glyph_cnt = pinfo["glyph_count_estimate"]
                    page_runs.append(
                        {
                            "doc_id": doc_id,
                            "page_number": pno,
                            "layout_type": doc_info["layout_type"],
                            "glyph_count": glyph_cnt,
                            "region_count": len(stage8_res.regions),
                            "decision_count": len(stage8_res.all_decisions),
                            "outcome_counts": outcome_counts,
                            "detected_columns": stage8_res.metadata.column_count,
                            "body_font_size": stage8_res.metadata.body_font_size,
                            "stage8_extract_ms": round(extract_ms, 3),
                            "stage8_per_glyph_us": round((extract_ms * 1000.0) / max(1, glyph_cnt), 2),
                            "stage8_peak_memory_bytes": peak_bytes,
                            "prod_parser_ms": round(prod_ms, 3),
                            "typst_compile_total_ms": round(page_typst_ms, 3),
                            "regions": region_summaries,
                            "prod_equation_block_count": sum(1 for b in prod_blocks if b["block_type"] == "equation"),
                        }
                    )

        temp_disk_bytes = sum(f.stat().st_size for f in td_p.rglob("*") if f.is_file())

    raw_trace = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "environment": {
            "platform": platform.platform(),
            "python_version": sys.version.split()[0],
            "pymupdf_version": getattr(fitz, "__version__", "unknown"),
            "typst_version": subprocess.check_output(["typst", "--version"], text=True).strip() if typst_bin else None,
        },
        "temp_disk_usage_bytes": temp_disk_bytes,
        "mc_override_registry_block_count": len(mc_override_by_id),
        "page_runs": page_runs,
        "item_traces": item_traces,
    }
    raw_path = report_root / "raw_extraction_trace.json"
    raw_path.write_text(json.dumps(raw_trace, indent=2, ensure_ascii=False), encoding="utf-8")
    return raw_trace


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 9 real-world mathematical PDF validation runner")
    parser.add_argument("--phase", choices=["manifest", "crops", "evaluate"], required=True)
    args = parser.parse_args(argv)
    if args.phase == "manifest":
        m = run_manifest_phase()
        print(f"Manifest generated: {m['document_count']} docs, {m['total_selected_pages']} pages")
    elif args.phase == "crops":
        c = render_ground_truth_crops()
        print(f"Generated {len(c)} ground-truth crops")
    elif args.phase == "evaluate":
        r = run_evaluate_phase()
        print(f"Evaluated {len(r['page_runs'])} pages, {len(r['item_traces'])} GT items, temp={r['temp_disk_usage_bytes']}B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
