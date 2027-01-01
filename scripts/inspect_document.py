#!/usr/bin/env python3
"""Inspect a source PDF (or discover PDFs in Android shared storage)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure repo root is importable when invoked directly
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.intake import (
    build_intake_plan,
    format_intake_prompt,
    resolve_manifest_path,
    save_manifest_run,
)
from engine.ir import StateStore
from engine.tone import detect_document_type
from parsers.base import (
    SUPPORTED_EXTENSIONS,
    discover_documents,
    get_parser,
    normalize_inspection_report,
)


def _format_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


def _print_human_report(report_dict: dict) -> None:
    fmt = str(report_dict.get("source_format") or "unknown").upper()
    pdf_class = report_dict.get("pdf_classification")
    print("=" * 68)
    print(f"Document Inspection: {report_dict['title']}")
    print("=" * 68)
    print(f"Path:           {report_dict['source_path']}")
    print(f"Format:         {fmt} ({_format_size(report_dict['file_size_bytes'])})")
    print(f"SHA-256:        {report_dict['source_sha256']}")
    if pdf_class:
        print(f"Classification: {str(pdf_class).upper()}")
    det_type = report_dict.get("detected_doc_type")
    if isinstance(det_type, dict):
        print(f"Detected Type:  {det_type.get('doc_type')} (conf={float(det_type.get('confidence', 0.0)):.2f})")
    print(f"Pages/Sections: {report_dict['page_count']}")
    print(f"Images found:   {report_dict.get('image_count', report_dict.get('total_images', 0))}")
    if report_dict.get("equation_count"):
        print(f"Equations:      {report_dict['equation_count']}")
    if report_dict.get("table_count"):
        print(f"Tables:         {report_dict['table_count']}")
    print(f"TOC present:    {'Yes' if report_dict['has_toc'] else 'No'} ({len(report_dict['toc_entries'])} entries)")

    if fmt == "PDF":
        ocr_pages = report_dict["ocr_dependent_pages"]
        if ocr_pages:
            preview = ", ".join(str(p) for p in ocr_pages[:20])
            suffix = f" ... (+{len(ocr_pages) - 20} more)" if len(ocr_pages) > 20 else ""
            print(f"OCR-needed pgs: {len(ocr_pages)} [{preview}{suffix}]")
        else:
            print("OCR-needed pgs: 0 (all pages digitally extractable)")

    print("\nChapter / Section Breakdown:")
    for ch in report_dict["chapters"]:
        src_tag = ch.get("detection_source", "unknown")
        conf = ch.get("confidence")
        conf_str = f", conf={conf:.2f}" if isinstance(conf, (int, float)) else ""
        sp = ch.get("start_page")
        ep = ch.get("end_page")
        pg_info = f"pages {sp}-{ep}, {ch.get('page_count', 1)} pp, " if sp is not None and ep is not None else ""
        print(f"  - {ch['chapter_id']}: {ch['title']} ({pg_info}src={src_tag}{conf_str})")

    if report_dict["page_stats"]:
        print("\nPer-Page / Spine Summary (first 15):")
        for st in report_dict["page_stats"][:15]:
            ocr_reason = st.get("ocr_reason")
            if st.get("ocr_needed"):
                ocr_flag = f" [OCR: {ocr_reason}]" if ocr_reason else " [OCR]"
            else:
                ocr_flag = ""
            img_ratio = st.get("image_area_ratio")
            ratio_str = f" ({img_ratio*100:4.1f}%)" if isinstance(img_ratio, (int, float)) else ""
            print(
                f"  #{st['page']:>4}: {st.get('classification', fmt.lower()):<7} | "
                f"chars={st.get('char_count', 0):>5} | words={st.get('word_count', 0):>4} | "
                f"imgs={st.get('image_count', 0):>2}{ratio_str}{ocr_flag}"
            )
        if len(report_dict["page_stats"]) > 15:
            print(f"  ... ({len(report_dict['page_stats']) - 15} more; use --json for full breakdown)")

    if report_dict["warnings"]:
        print("\nWarnings:")
        for w in report_dict["warnings"]:
            print(f"  ! {w}")


def _configure_utf8_stdio() -> None:
    """Ensure stdout/stderr emit UTF-8 cleanly even under Windows cp1252 consoles."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(
        description="Inspect a PDF, EPUB, or DOCX document, or discover documents in default storage folders."
    )
    parser.add_argument("--input", "-i", type=str, help="Path to source document (.pdf, .epub, .docx)")
    parser.add_argument(
        "--discover",
        nargs="?",
        const="",
        default=None,
        help="Search platform document folders (~/Downloads, ~/Documents; plus Android shared storage on Termux) for PDF/EPUB/DOCX files",
    )
    parser.add_argument(
        "--format",
        choices=("pdf", "epub", "docx"),
        default=None,
        help="Optional extension filter when using --discover",
    )
    parser.add_argument(
        "--intake",
        action="store_true",
        help="Run interactive pre-flight 6-slot clarification & tone selection check.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run 6-slot pre-flight gate, persist `.mmxlate/manifest.json`, and exit without translating.",
    )
    parser.add_argument("--output", "-o", type=str, default=None, help="Proposed output path for --intake / --dry-run.")
    parser.add_argument(
        "--output-format",
        choices=("pdf", "epub", "typst"),
        default=None,
        help="Proposed output format for --intake / --dry-run (`pdf`, `epub`, or `typst`).",
    )
    parser.add_argument(
        "--pdf-mode",
        choices=("text", "ocr", "auto"),
        default=None,
        help="Proposed PDF mode (`text`, `ocr`, `auto`) for --intake / --dry-run.",
    )
    parser.add_argument(
        "--ocr",
        choices=("auto", "force", "off"),
        default=None,
        help="Parser OCR mode (`auto`, `force`, `off`) for --intake / --dry-run.",
    )
    parser.add_argument(
        "--mode",
        choices=("chapter", "full-book"),
        default=None,
        help="Proposed translation mode for --intake / --dry-run.",
    )
    parser.add_argument("--chapter", type=str, default=None, help="Proposed chapter selector for --intake / --dry-run.")
    parser.add_argument("--scope", type=str, default=None, help="Proposed scope (`all`, chapter ID/range) for --intake / --dry-run.")
    parser.add_argument("--pages", type=str, default=None, help="Proposed 1-based page slice for --intake / --dry-run.")
    parser.add_argument(
        "--collision",
        choices=("resume", "skip", "overwrite"),
        default=None,
        help="Collision policy (`resume`, `skip`, `overwrite`) for --intake / --dry-run.",
    )
    parser.add_argument(
        "--cache-action",
        choices=("continue", "archive-and-fresh", "reset"),
        default=None,
        help="Explicit action when an existing progress DB is present (`continue` on exact match only, `archive-and-fresh`, or `reset`).",
    )
    parser.add_argument(
        "--layout-mode",
        choices=("preserve-slide", "a4-reflow", "images-separate"),
        default=None,
        help="Slide/landscape layout mode (`preserve-slide`, `a4-reflow`, or `images-separate`). Required interactively when a slide deck is detected.",
    )
    parser.add_argument(
        "--glossary",
        type=str,
        default=str(REPO_ROOT / "config" / "glossary.json"),
        help="Path to base glossary JSON for --intake / --dry-run.",
    )
    parser.add_argument(
        "--override-glossary",
        type=str,
        default=None,
        help="Optional override glossary JSON for --intake / --dry-run.",
    )
    parser.add_argument(
        "--workspace",
        type=str,
        default=str(REPO_ROOT / "workspace"),
        help="Workspace directory (default: <repo>/workspace).",
    )
    parser.add_argument("--db", type=str, default=None, help="Optional SQLite progress DB path for --intake / --dry-run.")
    parser.add_argument("--manifest", type=str, default=None, help="Optional `.mmxlate/manifest.json` path.")
    parser.add_argument("--tone", type=str, default=None, help="Tone preset ID or custom description for --intake.")
    parser.add_argument("--doc-type", type=str, default=None, help="Explicit document type override for --intake.")
    reg_grp = parser.add_mutually_exclusive_group()
    reg_grp.add_argument("--mixed-register", dest="mixed_register", action="store_true", default=None)
    reg_grp.add_argument("--no-mixed-register", dest="mixed_register", action="store_false")
    parser.add_argument(
        "--notes-mode",
        choices=("none", "appendix", "chapter-end"),
        default="appendix",
        help="Translation notes placement mode for --intake (default: appendix).",
    )
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    args = parser.parse_args(argv)

    if args.discover is not None:
        exts = (f".{args.format}",) if args.format else SUPPORTED_EXTENSIONS
        docs = discover_documents(query=args.discover or None, extensions=exts)
        if args.json:
            print(json.dumps({"documents": docs, "count": len(docs)}, indent=2, ensure_ascii=False))
        else:
            print(f"Found {len(docs)} document(s) ({', '.join(exts)}):")
            for d in docs:
                print(f"  - {d['path']} ({_format_size(d['size_bytes'])})")
        return 0

    if args.intake or args.dry_run:
        report_dict: dict | None = None
        ir_preview = None
        ch_res_preview = None
        if args.input:
            in_p = Path(args.input).expanduser()
            if in_p.exists() and in_p.is_file() and in_p.suffix.lower() in SUPPORTED_EXTENSIONS:
                try:
                    doc_parser = get_parser(args.input)
                    report_dict = normalize_inspection_report(doc_parser.inspect(args.input))
                    report_dict["detected_doc_type"] = detect_document_type(report_dict).to_dict()
                except Exception:
                    report_dict = None
        elif args.db:
            db_p = Path(args.db).expanduser().resolve()
            if db_p.exists() and db_p.is_file():
                with StateStore(db_p) as store:
                    ir_preview = store.load_document()
                    if args.chapter and not args.scope and not args.pages:
                        ch_res_preview = store.resolve_chapter_selector(args.chapter)

        m_path = resolve_manifest_path(
            workspace=args.workspace,
            manifest_path=args.manifest,
            repo_root=REPO_ROOT,
        )
        intake_plan = build_intake_plan(
            source_path=args.input,
            inspection_report=report_dict,
            ir=ir_preview,
            output_path=args.output,
            output_format=args.output_format,
            mode=args.mode,
            chapter=args.chapter,
            chapter_resolution=ch_res_preview,
            explicit_tone=args.tone,
            explicit_doc_type=args.doc_type,
            mixed_register=args.mixed_register,
            notes_mode=args.notes_mode,
            pdf_mode=args.pdf_mode,
            ocr_mode=args.ocr,
            scope=args.scope,
            pages=args.pages,
            collision=args.collision,
            cache_action=args.cache_action,
            layout_mode=args.layout_mode,
            glossary_path=args.glossary,
            override_glossary_path=args.override_glossary,
            workspace_dir=args.workspace,
            db_path=args.db,
            manifest_path=m_path,
        )
        if args.dry_run:
            saved_m, run_id = save_manifest_run(
                m_path,
                plan=intake_plan,
                status=intake_plan["gate_status"],
                db_path=intake_plan.get("db_path"),
                doc_id=intake_plan.get("doc_id"),
            )
            intake_plan["manifest_path"] = str(saved_m)
            intake_plan["run_id"] = run_id
            intake_plan["manifest_written"] = True
        else:
            intake_plan["manifest_written"] = False

        if args.json:
            print(
                json.dumps(
                    {"inspection": report_dict, "intake_plan": intake_plan},
                    indent=2,
                    ensure_ascii=False,
                )
            )
        else:
            if report_dict is not None:
                _print_human_report(report_dict)
                print("")
            print(format_intake_prompt(intake_plan))
        return int(intake_plan.get("exit_code", 2))

    if not args.input:
        parser.error("Provide --input <document_path> or --discover [query]")

    doc_parser = get_parser(args.input)
    report = doc_parser.inspect(args.input)
    report_dict = normalize_inspection_report(report)
    report_dict["detected_doc_type"] = detect_document_type(report_dict).to_dict()

    if args.json:
        print(json.dumps(report_dict, indent=2, ensure_ascii=False))
    else:
        _print_human_report(report_dict)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
