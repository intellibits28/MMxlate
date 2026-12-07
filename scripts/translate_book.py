#!/usr/bin/env python3
"""Unified end-to-end orchestrator for Chapter Mode & Full-Book Mode translation.

Flow:
1. Inspect & stream-extract source PDF (preserving verified cache on re-extract)
2. Resolve target chapter(s) via SQLite StateStore (fail clearly on ambiguity)
3. Translate sequentially via DocumentTranslator (reusing verified chapters with 0 model calls)
4. Rebuild standalone Chapter PDF or unified Full-Book PDF (optional --emit-chapters)
5. Validate via QA gate (marking verified chapters in SQLite) & deliver atomically
6. Emit structured JSON / human-readable summary metrics
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.context_manager import DEFAULT_STYLE_PATH
from engine.intake import build_intake_plan, format_intake_prompt
from engine.ir import StateStore, compute_sha256
from engine.notes import analyze_extraction_uncertainty, save_translation_notes_report
from engine.translator import ChapterSelectionError, DocumentTranslator, TranslationConfig
from exporters.epub_exporter import EPUBExporter
from exporters.pdf_exporter import IncompleteTranslationError, TypstPDFExporter
from parsers.base import get_parser, normalize_inspection_report, parse_page_range
from scripts.validate_output import validate as run_qa_validate


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end Agy Document Translator orchestrator (Chapter Mode & Full-Book Mode)."
    )
    parser.add_argument(
        "--mode",
        choices=("chapter", "full-book"),
        default=None,
        help="Translation mode (defaults to 'chapter' when --chapter is given, else 'full-book').",
    )
    parser.add_argument(
        "--chapter",
        type=str,
        default=None,
        help="Chapter selector (chapter_id, 1-based number, or chapter title/name).",
    )
    parser.add_argument("--input", "-i", type=str, default=None, help="Path to source PDF.")
    parser.add_argument(
        "--db",
        type=str,
        default=None,
        help="Optional SQLite progress DB path (defaults to <workspace>/progress/<doc_id>.db).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        required=False,
        default=None,
        help="Destination Burmese PDF path (NEVER overwrites source file; optional when --intake or --yes is used).",
    )
    parser.add_argument(
        "--workspace",
        type=str,
        default=str(REPO_ROOT / "workspace"),
        help="Workspace directory (default: <repo>/workspace).",
    )
    parser.add_argument("--doc-id", type=str, default=None, help="Optional custom document ID.")
    parser.add_argument(
        "--pages",
        type=str,
        default=None,
        help="Optional 1-based page slice for extraction (e.g. '1-5').",
    )
    parser.add_argument(
        "--ocr",
        choices=("auto", "force", "off"),
        default="auto",
        help="PDF OCR mode: auto (OCR scanned/mixed pages), force (OCR all pages), off (skip OCR on scanned pages).",
    )
    parser.add_argument(
        "--ocr-lang",
        type=str,
        default="eng",
        help="Tesseract OCR language code(s) for scanned PDF pages (default: eng).",
    )
    parser.add_argument(
        "--ocr-dpi",
        type=int,
        default=300,
        help="Render DPI for scanned PDF OCR pages (default: 300).",
    )
    parser.add_argument(
        "--ocr-min-conf",
        type=float,
        default=70.0,
        help="Minimum OCR confidence threshold before flagging manual review (default: 70.0).",
    )
    parser.add_argument(
        "--adapter",
        choices=("agy", "claude", "codex", "gemini", "cli", "openai", "batch-export", "batch-import"),
        default="agy",
        help="Translation backend adapter (default: agy).",
    )
    parser.add_argument(
        "--cli-cmd",
        type=str,
        default=None,
        help="Custom CLI command template when using --adapter cli (or set MMXLATE_CLI_CMD).",
    )
    parser.add_argument("--model", type=str, default=None, help="Optional model name.")
    parser.add_argument(
        "--effort",
        type=str,
        default=None,
        choices=("low", "medium", "high", "xhigh", "max"),
        help="Optional reasoning effort.",
    )
    parser.add_argument(
        "--register",
        type=str,
        default="Clear, informative, natural Burmese",
        help="Target tone/register per STYLE.md Section 2.",
    )
    parser.add_argument(
        "--tone",
        type=str,
        default=None,
        help="Tone preset ID (academic_paper, textbook_tutorial, technical_manual, etc.) or custom tone description.",
    )
    parser.add_argument(
        "--doc-type",
        type=str,
        default=None,
        help="Explicit document type override for Auto Tone Selection.",
    )
    reg_grp = parser.add_mutually_exclusive_group()
    reg_grp.add_argument(
        "--mixed-register",
        dest="mixed_register",
        action="store_true",
        default=None,
        help="Enable mixed-register adaptation (accessible prose + formal technical definitions/math).",
    )
    reg_grp.add_argument(
        "--no-mixed-register",
        dest="mixed_register",
        action="store_false",
        help="Use a uniform register across all blocks.",
    )
    parser.add_argument(
        "--notes-mode",
        choices=("none", "appendix", "chapter-end"),
        default="appendix",
        help="Where to render non-dismissed Translation Notes in output PDF (default: appendix).",
    )
    parser.add_argument(
        "--notes-overrides",
        type=str,
        default=None,
        help="Optional JSON file overriding/dismissing/confirming Translation Notes.",
    )
    parser.add_argument(
        "--first-line-indent",
        type=str,
        default="1.8em",
        help="Paragraph first-line tab indent for Typst prose (e.g. 1.8em, 0pt; default: 1.8em).",
    )
    parser.add_argument(
        "--compact-prompt",
        action="store_true",
        help="Use compact core prompt (~350-450 tokens) instead of sending full STYLE.md every chunk.",
    )
    parser.add_argument(
        "--no-dedupe",
        action="store_true",
        help="Disable SQLite hash deduplication of identical repeated blocks.",
    )
    parser.add_argument(
        "--intake",
        action="store_true",
        help="Inspect request & print grouped clarifying questions (output, tone/doc-type, chapter scope) without translating unless --yes is passed.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Auto-confirm proposed safe defaults (including default output path) without blocking on intake prompt.",
    )
    parser.add_argument(
        "--glossary",
        type=str,
        default=str(REPO_ROOT / "config" / "glossary.json"),
        help="Path to base glossary JSON.",
    )
    parser.add_argument(
        "--override-glossary",
        type=str,
        default=None,
        help="Optional project-specific override glossary JSON.",
    )
    parser.add_argument(
        "--style",
        type=str,
        default=str(DEFAULT_STYLE_PATH),
        help="Path to STYLE.md (mandatory before every translation run).",
    )
    parser.add_argument(
        "--batch-file",
        type=str,
        default=None,
        help="Batch prompt/response JSON path for batch-export / batch-import adapters.",
    )
    parser.add_argument(
        "--emit-chapters",
        action="store_true",
        help="In full-book mode, also emit standalone per-chapter PDFs under workspace/temp/<doc_id>/chapters/.",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Retry ONLY failed/needs_review blocks without re-translating completed blocks.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-translation even if blocks/chapters are already cached.",
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=None,
        help="Optional cap on number of model chunks in this run (useful for resumable/batched runs).",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow rebuilding PDF even if unfinished blocks remain (explicit opt-in).",
    )
    parser.add_argument("--keep-typ", action="store_true", help="Keep generated Typst (.typ) files.")
    parser.add_argument("--timeout", type=int, default=180, help="Per-chunk timeout in seconds.")
    parser.add_argument("--report-out", type=str, default=None, help="Optional QA report output path.")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON metrics.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging to stderr.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    mode = args.mode or ("chapter" if args.chapter else "full-book")
    if mode == "chapter" and not args.chapter and not (args.intake and not args.yes):
        print("ERROR: --mode chapter requires --chapter <selector>", file=sys.stderr)
        return 2
    if not args.input and not args.db:
        print("ERROR: Provide --input <source.pdf> and/or --db <progress.db>", file=sys.stderr)
        return 2

    workspace = Path(args.workspace).expanduser().resolve()
    reports_dir = workspace / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    style_path = Path(args.style).expanduser().resolve()
    glossary_path = Path(args.glossary).expanduser().resolve()
    override_glossary_path = (
        Path(args.override_glossary).expanduser().resolve() if args.override_glossary else None
    )

    explicit_reg_for_intake = (
        args.register if args.register != "Clear, informative, natural Burmese" else None
    )

    # Pre-flight Interactive Intake (--intake without --yes): 0 extraction writes, 0 model calls
    if args.intake and not args.yes:
        if args.input:
            doc_parser = get_parser(args.input)
            insp_report = normalize_inspection_report(doc_parser.inspect(args.input))
            intake_plan = build_intake_plan(
                source_path=args.input,
                inspection_report=insp_report,
                output_path=args.output,
                mode=args.mode,
                chapter=args.chapter,
                explicit_tone=args.tone,
                explicit_register=explicit_reg_for_intake,
                explicit_doc_type=args.doc_type,
                mixed_register=args.mixed_register,
                notes_mode=args.notes_mode,
            )
        else:
            db_preview = Path(args.db).expanduser().resolve()
            if not db_preview.exists():
                print(f"ERROR: SQLite progress DB not found: {db_preview}", file=sys.stderr)
                return 1
            with StateStore(db_preview) as store:
                ir_preview = store.load_document()
                ch_res = store.resolve_chapter_selector(args.chapter) if args.chapter else None
            intake_plan = build_intake_plan(
                source_path=ir_preview.source_path,
                ir=ir_preview,
                output_path=args.output,
                mode=args.mode,
                chapter=args.chapter,
                chapter_resolution=ch_res,
                explicit_tone=args.tone,
                explicit_register=explicit_reg_for_intake,
                explicit_doc_type=args.doc_type,
                mixed_register=args.mixed_register,
                notes_mode=args.notes_mode,
            )
        if args.json:
            print(json.dumps(intake_plan, indent=2, ensure_ascii=False))
        else:
            print(format_intake_prompt(intake_plan))
        return 0

    output_path_str: str | None = args.output
    if not output_path_str and args.adapter != "batch-export":
        if args.yes:
            src_hint = args.input or args.db
            default_plan = build_intake_plan(
                source_path=str(src_hint),
                output_path=None,
                mode=args.mode,
                chapter=args.chapter,
                explicit_tone=args.tone,
                explicit_register=explicit_reg_for_intake,
                explicit_doc_type=args.doc_type,
                mixed_register=args.mixed_register,
                notes_mode=args.notes_mode,
            )
            output_path_str = default_plan["proposed_defaults"]["output_path"]
        else:
            print(
                "ERROR: --output <dest.pdf> is required (or pass --intake to review defaults, or --yes to auto-select safe default output path).",
                file=sys.stderr,
            )
            return 2

    upsert_info: dict[str, Any] = {}
    chapter_detection: dict[str, Any] = {}
    ocr_summary: dict[str, Any] | None = None
    source_sha256 = ""

    # Step 1: Inspect & streaming extract (if --input provided; supports .pdf, .epub, .docx)
    if args.input:
        doc_parser = get_parser(args.input)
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
        source_sha256 = ir.source_sha256
        chapter_detection = ir.metadata.get("chapter_detection", {})
        ocr_summary = ir.metadata.get("ocr_summary")

        ir_json_path = workspace / "temp" / ir.doc_id / "document_ir.json"
        ir_json_path.parent.mkdir(parents=True, exist_ok=True)
        ir.save_json(ir_json_path)

        if args.db:
            db_path = Path(args.db).expanduser().resolve()
            db_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            progress_dir = workspace / "progress"
            progress_dir.mkdir(parents=True, exist_ok=True)
            db_path = progress_dir / f"{ir.doc_id}.db"

        style_sha = compute_sha256(style_path) if style_path.exists() else ""
        extraction_notes = analyze_extraction_uncertainty(ir)
        with StateStore(db_path) as store:
            upsert_info = store.upsert_document(
                ir,
                style_sha256=style_sha,
                preserve_translations=True,
            )
            if extraction_notes:
                store.upsert_translation_notes(extraction_notes)
            save_translation_notes_report(
                reports_dir / f"{ir.doc_id}_translation_notes.json",
                ir.doc_id,
                store.get_translation_notes(include_dismissed=True),
            )
            if chapter_detection:
                store.update_project_meta(chapter_detection=chapter_detection)
    else:
        db_path = Path(args.db).expanduser().resolve()
        if not db_path.exists():
            print(f"ERROR: SQLite progress DB not found: {db_path}", file=sys.stderr)
            return 1
        with StateStore(db_path) as store:
            meta = store.get_project_meta()
            source_sha256 = str(meta.get("source_sha256", ""))
            chapter_detection = meta.get("chapter_detection") or {}
            loaded_meta = store.load_document().metadata or {}
            ocr_summary = loaded_meta.get("ocr_summary")

    # Step 2: Resolve chapter selector early so ambiguous/missing selectors fail before any model call
    resolved_chapter_id: str | None = None
    with StateStore(db_path) as store:
        all_chapters = store.get_chapters()
        chapters_total = len(all_chapters)
        if mode == "chapter":
            res = store.resolve_chapter_selector(args.chapter)
            if res["status"] != "matched":
                payload = {
                    "status": "chapter_selection_error",
                    "selector": args.chapter,
                    "resolution": res,
                }
                if args.json:
                    print(json.dumps(payload, indent=2, ensure_ascii=False))
                else:
                    print(
                        f"ERROR: Could not resolve chapter {args.chapter!r} ({res['status']}).",
                        file=sys.stderr,
                    )
                    if res.get("reason"):
                        print(f"Reason: {res['reason']}", file=sys.stderr)
                    for cand in res.get("candidates") or res.get("available") or []:
                        print(
                            f"  - {cand.get('chapter_id')}: {cand.get('title')} "
                            f"(pp. {cand.get('start_page')}-{cand.get('end_page')})",
                            file=sys.stderr,
                        )
                return 2
            resolved_chapter_id = res["chapter"].chapter_id

    # Step 3: Sequential chapter-by-chapter translation (with cache reuse + selective invalidation)
    t_config = TranslationConfig(
        db_path=db_path,
        style_path=style_path,
        glossary_path=glossary_path,
        override_glossary_path=override_glossary_path,
        reports_dir=reports_dir,
        mode=mode,
        adapter_name=args.adapter,
        cli_cmd=args.cli_cmd,
        model=args.model,
        effort=args.effort,
        chapter_id=resolved_chapter_id if mode == "chapter" else None,
        force=args.force,
        retry_failed=args.retry_failed,
        max_chunks=args.max_chunks,
        register=args.register,
        tone=args.tone,
        doc_type=args.doc_type,
        mixed_register=args.mixed_register,
        compact_prompt=args.compact_prompt,
        notes_overrides_path=(
            Path(args.notes_overrides).expanduser().resolve() if args.notes_overrides else None
        ),
        deduplicate_blocks=not args.no_dedupe,
        batch_file=Path(args.batch_file).expanduser().resolve() if args.batch_file else None,
        timeout_seconds=args.timeout,
    )

    try:
        translator = DocumentTranslator(t_config)
        t_summary = translator.run()
    except ChapterSelectionError as exc:
        payload = {
            "status": "chapter_selection_error",
            "error": str(exc),
            "resolution": exc.resolution,
        }
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    t_dict = t_summary.to_dict()
    total_invalidated = int(t_dict.get("invalidated_blocks", 0)) + int(
        upsert_info.get("invalidated_blocks", 0)
    )

    # For batch-export, stop after exporting prompts (no PDF rebuild yet)
    if args.adapter == "batch-export":
        result_payload = {
            "status": "batch_exported",
            "mode": mode,
            "doc_id": t_summary.doc_id,
            "db_path": str(db_path),
            "batch_export_path": t_summary.batch_export_path,
            "chapters_total": chapters_total,
            "chapters_reused": t_dict.get("chapters_reused", []),
            "cache_hit_blocks": t_dict.get("cache_hit_blocks", 0),
            "invalidated_blocks": total_invalidated,
            "changed_terms": t_dict.get("changed_terms", []),
            "source_sha256": source_sha256,
            "ocr_summary": ocr_summary,
            "translation": t_dict,
        }
        if args.json:
            print(json.dumps(result_payload, indent=2, ensure_ascii=False))
        else:
            print(f"Batch prompts exported to: {t_summary.batch_export_path}")
        return 0

    assert output_path_str is not None
    is_epub_output = Path(output_path_str).suffix.lower() == ".epub"

    # If interrupted or failed and --allow-partial was not requested, report cleanly without building an incomplete output
    with StateStore(db_path) as store:
        ir = store.load_document()
        active_notes = (
            store.get_translation_notes(
                chapter_id=resolved_chapter_id if mode == "chapter" else None,
                include_dismissed=False,
            )
            if args.notes_mode != "none"
            else []
        )
        exporter: Any = EPUBExporter() if is_epub_output else TypstPDFExporter(first_line_indent=args.first_line_indent)
        comp_check = exporter._check_completeness(
            ir, chapter_id=resolved_chapter_id if mode == "chapter" else None
        )

    if (not comp_check["is_complete"]) and (not args.allow_partial):
        result_payload = {
            "status": "interrupted" if t_dict.get("interrupted") else "incomplete",
            "mode": mode,
            "doc_id": ir.doc_id,
            "db_path": str(db_path),
            "chapters_total": chapters_total,
            "chapters_reused": t_dict.get("chapters_reused", []),
            "cache_hit_blocks": t_dict.get("cache_hit_blocks", 0),
            "invalidated_blocks": total_invalidated,
            "changed_terms": t_dict.get("changed_terms", []),
            "newly_translated": t_dict.get("newly_translated", 0),
            "skipped_blocks": t_dict.get("skipped_blocks", 0),
            "model_calls": t_dict.get("model_calls", 0),
            "retries_performed": t_dict.get("retries_performed", 0),
            "interrupted": bool(t_dict.get("interrupted", False)),
            "failures": t_dict.get("failed_blocks", 0),
            "incomplete": comp_check,
            "output_path": None,
            "output_sha256": None,
            "source_sha256": source_sha256,
            "style_sha256": t_dict.get("style_sha256", ""),
            "glossary_sha256": t_dict.get("glossary_sha256", ""),
            "upsert": upsert_info,
            "ocr_summary": ocr_summary,
            "translation": t_dict,
        }
        if args.json:
            print(json.dumps(result_payload, indent=2, ensure_ascii=False))
        else:
            print(
                f"Translation paused/incomplete ({comp_check['incomplete_blocks']} unfinished block(s)); "
                "PDF rebuild skipped. Re-run to resume (or pass --retry-failed / --allow-partial).",
                file=sys.stderr,
            )
        return 0 if t_dict.get("interrupted") and t_dict.get("failed_blocks", 0) == 0 else 1

    # Step 4: Rebuild Chapter or Full-Book output (EPUB 3 or Typst PDF) + atomic delivery
    try:
        if is_epub_output:
            export_res = exporter.export_epub(
                ir=ir,
                output_path=output_path_str,
                workspace_dir=workspace,
                chapter_id=resolved_chapter_id if mode == "chapter" else None,
                allow_partial=args.allow_partial,
                translation_notes=active_notes,
                notes_mode=args.notes_mode,
            )
            chapter_outputs: list[dict[str, Any]] = []
        else:
            export_res = exporter.export_pdf(
                ir=ir,
                output_path=output_path_str,
                workspace_dir=workspace,
                chapter_id=resolved_chapter_id if mode == "chapter" else None,
                keep_typ=args.keep_typ,
                allow_partial=args.allow_partial,
                emit_chapters=(args.emit_chapters and mode == "full-book"),
                translation_notes=active_notes,
                notes_mode=args.notes_mode,
            )
            chapter_outputs = export_res.chapter_pdfs
    except IncompleteTranslationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 3

    scope = resolved_chapter_id if mode == "chapter" and resolved_chapter_id else "full_document"
    with StateStore(db_path) as store:
        store.record_output(
            scope=scope,
            output_path=str(export_res.output_pdf_path),
            sha256=export_res.sha256,
        )
        for ch_pdf in chapter_outputs:
            store.record_output(
                scope=ch_pdf["chapter_id"],
                output_path=str(ch_pdf["pdf_path"]),
                sha256=ch_pdf["sha256"],
            )

    # Step 5: Mandatory QA validation (also marks verified chapters in SQLite)
    qa_report, qa_json_path, qa_md_path = run_qa_validate(
        db_path=db_path,
        pdf_path=export_res.output_pdf_path,
        report_out=args.report_out or str(reports_dir),
        scope=f"chapter:{resolved_chapter_id}" if mode == "chapter" and resolved_chapter_id else "document",
        chapter_selector=resolved_chapter_id if mode == "chapter" else None,
        glossary_path=Path(args.glossary).expanduser().resolve(),
        override_glossary_path=(
            Path(args.override_glossary).expanduser().resolve()
            if args.override_glossary
            else None
        ),
    )

    # Step 6: Structured final metrics
    final_payload = {
        "status": qa_report.get("validation_status", "unknown"),
        "mode": mode,
        "scope": scope,
        "doc_id": ir.doc_id,
        "db_path": str(db_path),
        "chapters_total": chapters_total,
        "chapters_requested": t_dict.get("chapters_requested", []),
        "chapters_reused": t_dict.get("chapters_reused", []),
        "cache_hit_blocks": t_dict.get("cache_hit_blocks", 0),
        "deduped_blocks": t_dict.get("deduped_blocks", 0),
        "invalidated_blocks": total_invalidated,
        "config_invalidated": t_dict.get("config_invalidated", 0),
        "changed_terms": t_dict.get("changed_terms", []),
        "newly_translated": t_dict.get("newly_translated", 0),
        "skipped_blocks": t_dict.get("skipped_blocks", 0),
        "model_calls": t_dict.get("model_calls", 0),
        "retries_performed": t_dict.get("retries_performed", 0),
        "interrupted": bool(t_dict.get("interrupted", False)),
        "failures": t_dict.get("failed_blocks", 0),
        "tone_profile": t_dict.get("tone_profile", {}),
        "notes_mode": args.notes_mode,
        "translation_notes_count": t_dict.get("translation_notes_count", 0),
        "translation_notes_rendered": export_res.translation_notes_rendered,
        "translation_notes_path": t_dict.get("translation_notes_path"),
        "output_path": str(export_res.output_pdf_path),
        "chapter_pdfs": chapter_outputs,
        "source_sha256": source_sha256,
        "output_sha256": export_res.sha256,
        "style_sha256": t_dict.get("style_sha256", ""),
        "glossary_sha256": t_dict.get("glossary_sha256", ""),
        "validation_status": qa_report.get("validation_status", "unknown"),
        "full_completion": qa_report.get("full_completion", False),
        "qa_report_json": str(qa_json_path),
        "qa_report_md": str(qa_md_path),
        "chapter_detection": chapter_detection,
        "ocr_summary": ocr_summary,
        "upsert": upsert_info,
    }

    if args.json:
        print(json.dumps(final_payload, indent=2, ensure_ascii=False))
    else:
        print("=" * 68)
        print(f"Agy Document Translator ({mode}: {scope}) — {final_payload['validation_status'].upper()}")
        print("=" * 68)
        print(f"Document ID:        {ir.doc_id}")
        print(f"Chapters:           {len(t_dict.get('chapters_requested', []))}/{chapters_total} (reused={t_dict.get('chapters_reused', [])})")
        print(f"Cache hits:         {t_dict.get('cache_hit_blocks', 0)} blocks (deduped={t_dict.get('deduped_blocks', 0)})")
        print(f"Invalidated:        {total_invalidated} blocks (config={t_dict.get('config_invalidated', 0)})")
        print(f"Newly translated:   {t_dict.get('newly_translated', 0)} blocks ({t_dict.get('model_calls', 0)} model calls)")
        print(f"Failures:           {t_dict.get('failed_blocks', 0)}")
        tp = t_dict.get("tone_profile") or {}
        if tp:
            print(f"Tone / Mixed Reg:   {tp.get('preset_id')} (source={tp.get('source')}, mixed={tp.get('mixed_register')})")
        print(f"Translation Notes:  {t_dict.get('translation_notes_count', 0)} active | mode={args.notes_mode} | rendered={export_res.translation_notes_rendered}")
        if isinstance(ocr_summary, dict) and (
            ocr_summary.get("ocr_pages_processed") or ocr_summary.get("ocr_pages_unprocessed")
        ):
            print(
                f"OCR:                mode={ocr_summary.get('ocr_mode')} | "
                f"processed={ocr_summary.get('ocr_pages_processed')} | "
                f"unprocessed={ocr_summary.get('ocr_pages_unprocessed')} | "
                f"mean_conf={ocr_summary.get('mean_ocr_confidence')} | "
                f"manual_review={len(ocr_summary.get('manual_review_block_ids') or [])}"
            )
        print(f"Output PDF:         {export_res.output_pdf_path}")
        print(f"Output SHA-256:     {export_res.sha256}")
        if export_res.chapter_pdfs:
            print(f"Chapter PDFs:       {len(export_res.chapter_pdfs)} emitted")
        print(f"QA Report:          {qa_md_path}")

    return 0 if qa_report.get("validation_status") != "failed" and t_dict.get("failed_blocks", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
