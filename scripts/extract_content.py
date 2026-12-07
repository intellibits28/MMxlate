#!/usr/bin/env python3
"""Extract a PDF (digital, scanned, or mixed), EPUB, or DOCX into DocumentIR JSON + SQLite StateStore."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.ir import StateStore, compute_sha256
from engine.notes import analyze_extraction_uncertainty, save_translation_notes_report
from engine.tone import detect_document_type
from parsers.base import get_parser, normalize_inspection_report, parse_page_range


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract structured DocumentIR and visual/math assets from a PDF, EPUB, or DOCX."
    )
    parser.add_argument("--input", "-i", required=True, type=str, help="Path to source document (.pdf, .epub, .docx)")
    parser.add_argument(
        "--pages",
        type=str,
        default=None,
        help="Optional 1-based page/section range, e.g. '1-5' or '1,3,5-7'",
    )
    parser.add_argument(
        "--workspace",
        type=str,
        default=str(REPO_ROOT / "workspace"),
        help="Workspace directory (default: <repo>/workspace)",
    )
    parser.add_argument("--doc-id", type=str, default=None, help="Optional custom document ID")
    parser.add_argument(
        "--db",
        type=str,
        default=None,
        help="Optional explicit SQLite DB path (defaults to <workspace>/progress/<doc_id>.db)",
    )
    parser.add_argument(
        "--style",
        type=str,
        default=str(REPO_ROOT / "STYLE.md"),
        help="Path to STYLE.md (default: <repo>/STYLE.md)",
    )
    parser.add_argument(
        "--ocr",
        choices=("auto", "force", "off"),
        default="auto",
        help="PDF OCR mode: auto (OCR scanned/mixed pages), force (OCR all pages), off (skip OCR on scanned pages)",
    )
    parser.add_argument(
        "--ocr-lang",
        type=str,
        default="eng",
        help="Tesseract OCR language code(s) for scanned PDF pages (default: eng)",
    )
    parser.add_argument(
        "--ocr-dpi",
        type=int,
        default=300,
        help="Render DPI for scanned PDF OCR pages (default: 300)",
    )
    parser.add_argument(
        "--ocr-min-conf",
        type=float,
        default=70.0,
        help="Minimum OCR confidence threshold before flagging manual review (default: 70.0)",
    )
    parser.add_argument("--json", action="store_true", help="Output extraction summary as JSON")
    args = parser.parse_args(argv)

    workspace = Path(args.workspace).expanduser().resolve()
    doc_parser = get_parser(args.input)

    # Inspect first to validate page/section range and classification
    report_dict = normalize_inspection_report(doc_parser.inspect(args.input))
    selected_pages = parse_page_range(args.pages, report_dict["page_count"]) if args.pages else None

    if report_dict.get("source_format") == "pdf":
        ir = doc_parser.extract(
            source_path=args.input,
            workspace_dir=workspace,
            pages=selected_pages,
            doc_id=args.doc_id,
            ocr_mode=args.ocr,
            ocr_lang=args.ocr_lang,
            ocr_dpi=args.ocr_dpi,
            ocr_min_conf=args.ocr_min_conf,
        )
    else:
        ir = doc_parser.extract(
            source_path=args.input,
            workspace_dir=workspace,
            pages=selected_pages,
            doc_id=args.doc_id,
        )

    # Persist DocumentIR JSON under workspace/temp/<doc_id>/document_ir.json
    ir_json_path = workspace / "temp" / ir.doc_id / "document_ir.json"
    ir_json_path.parent.mkdir(parents=True, exist_ok=True)
    ir.save_json(ir_json_path)

    # Persist resumable state in SQLite DB (preserving verified translations on re-extract)
    if args.db:
        db_path = Path(args.db).expanduser().resolve()
        db_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        progress_dir = workspace / "progress"
        progress_dir.mkdir(parents=True, exist_ok=True)
        db_path = progress_dir / f"{ir.doc_id}.db"

    style_path = Path(args.style).expanduser().resolve()
    style_sha256 = compute_sha256(style_path) if style_path.exists() else ""

    notes_report_path = workspace / "reports" / f"{ir.doc_id}_translation_notes.json"
    notes_report_path.parent.mkdir(parents=True, exist_ok=True)
    extraction_notes = analyze_extraction_uncertainty(ir)
    detected_doc = detect_document_type(ir)

    with StateStore(db_path) as store:
        upsert_info = store.upsert_document(
            ir,
            style_sha256=style_sha256,
            preserve_translations=True,
        )
        if extraction_notes:
            store.upsert_translation_notes(extraction_notes)
        all_notes = store.get_translation_notes(include_dismissed=True)
        save_translation_notes_report(notes_report_path, ir.doc_id, all_notes)
        ch_detect = ir.metadata.get("chapter_detection")
        if isinstance(ch_detect, dict):
            store.update_project_meta(chapter_detection=ch_detect)

    type_counts = Counter(b.block_type for b in ir.blocks)
    status_counts = Counter(b.translation_status for b in ir.blocks)
    eq_modes = Counter(
        (b.formatting or {}).get("math_mode", "display")
        for b in ir.blocks
        if b.block_type == "equation"
    )
    img_count = sum(1 for b in ir.blocks if b.block_type in ("figure", "image"))

    summary = {
        "doc_id": ir.doc_id,
        "title": ir.title,
        "source_path": ir.source_path,
        "source_sha256": ir.source_sha256,
        "source_format": ir.source_format,
        "pdf_classification": ir.pdf_classification,
        "detected_doc_type": detected_doc.to_dict(),
        "pages_extracted": ir.page_count,
        "total_source_pages": report_dict["page_count"],
        "ocr_dependent_pages": ir.metadata.get("ocr_dependent_pages", []),
        "ocr_summary": ir.metadata.get("ocr_summary"),
        "chapters": len(ir.chapters),
        "chapter_detection": ir.metadata.get("chapter_detection", {}),
        "chapter_list": [
            {
                "chapter_id": ch.chapter_id,
                "title": ch.title,
                "start_page": ch.start_page,
                "end_page": ch.end_page,
                "detection_source": ch.detection_source,
                "confidence": ch.confidence,
                "start_block_id": ch.start_block_id,
                "end_block_id": ch.end_block_id,
            }
            for ch in ir.chapters
        ],
        "total_blocks": len(ir.blocks),
        "blocks_by_type": dict(sorted(type_counts.items())),
        "blocks_by_status": dict(sorted(status_counts.items())),
        "images_extracted": img_count,
        "equations_by_mode": dict(sorted(eq_modes.items())),
        "extraction_notes_count": len(extraction_notes),
        "translation_notes_path": str(notes_report_path),
        "upsert": upsert_info,
        "ir_json_path": str(ir_json_path),
        "db_path": str(db_path),
        "assets_dir": ir.metadata.get("assets_dir", ""),
    }

    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print("=" * 68)
        print(f"Extraction Complete: {ir.doc_id} ({ir.source_format.upper()})")
        print("=" * 68)
        print(f"Title:            {ir.title}")
        if ir.pdf_classification:
            print(f"Classification:   {ir.pdf_classification}")
        print(f"Detected Type:    {detected_doc.doc_type} (conf={detected_doc.confidence:.2f})")
        print(f"Pages/Sections:   {ir.page_count} / {report_dict['page_count']}")
        det = ir.metadata.get("chapter_detection", {})
        print(
            f"Chapters:         {len(ir.chapters)} "
            f"(source={det.get('source', 'unknown')}, conf={det.get('confidence', 0.0):.2f})"
        )
        print(f"Total blocks:     {len(ir.blocks)}")
        print(f"By type:          {dict(sorted(type_counts.items()))}")
        print(f"By status:        {dict(sorted(status_counts.items()))}")
        print(f"Images extracted: {img_count}")
        if eq_modes:
            print(f"Equations:        {dict(sorted(eq_modes.items()))}")
        ocr_sum = ir.metadata.get("ocr_summary")
        if isinstance(ocr_sum, dict) and (
            ocr_sum.get("ocr_pages_processed") or ocr_sum.get("ocr_pages_unprocessed")
        ):
            print(
                f"OCR:              mode={ocr_sum.get('ocr_mode')} | "
                f"processed={ocr_sum.get('ocr_pages_processed')} | "
                f"unprocessed={ocr_sum.get('ocr_pages_unprocessed')} | "
                f"mean_conf={ocr_sum.get('mean_ocr_confidence')} | "
                f"manual_review={len(ocr_sum.get('manual_review_block_ids') or [])}"
            )
        if upsert_info.get("source_changed"):
            print(
                f"Source changed:   preserved={upsert_info['preserved_blocks']}, "
                f"invalidated={upsert_info['invalidated_blocks']}, new={upsert_info['new_blocks']}"
            )
        print(f"IR JSON:          {ir_json_path}")
        print(f"SQLite DB:        {db_path}")
        print(f"Notes JSON:       {notes_report_path} ({len(extraction_notes)} extraction note(s))")
        print(f"Assets dir:       {ir.metadata.get('assets_dir', '')}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
