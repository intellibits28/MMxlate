#!/usr/bin/env python3
"""Unified end-to-end orchestrator for Chapter Mode & Full-Book Mode translation.

Flow:
0. Run 6-slot Intent & HITL Dry-Run Gate (`engine/intake.py`, `.mmxlate/manifest.json`)
1. Inspect & stream-extract source document (preserving verified cache on re-extract)
2. Resolve target chapter(s) via SQLite StateStore (fail clearly on ambiguity)
3. Translate sequentially via DocumentTranslator (reusing verified chapters with 0 model calls)
4. Rebuild standalone Chapter / Subset / Full-Book PDF, EPUB, or Typst source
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

from engine.cache_guard import (
    archive_progress_db,
    compare_cache_fingerprints,
    compute_block_map_hash,
    compute_current_fingerprint,
    get_current_extractor_version,
    inspect_existing_db_state,
    normalize_extractor_version,
    reset_progress_db,
)
from engine.context_manager import DEFAULT_STYLE_PATH
from engine.intake import (
    EXIT_AWAITING_CONFIRMATION,
    EXIT_SLOTS_INCOMPLETE,
    build_intake_plan,
    format_intake_prompt,
    load_manifest,
    resolve_manifest_path,
    save_manifest_run,
    verify_plan_confirmation,
)
from engine.ir import DocumentIR, StateStore, compute_sha256
from engine.notes import analyze_extraction_uncertainty, save_translation_notes_report
from engine.translator import ChapterSelectionError, DocumentTranslator, TranslationConfig
from exporters.epub_exporter import EPUBExporter
from exporters.pdf_exporter import IncompleteTranslationError, TypstPDFExporter
from parsers.base import (
    SUPPORTED_EXTENSIONS,
    get_parser,
    normalize_inspection_report,
    parse_page_range,
)
from qa.rendering import check_epub_rendering, check_rendering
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
    parser.add_argument(
        "--scope",
        type=str,
        default=None,
        help="Translation scope: 'all', single chapter selector, comma-separated list, or range (e.g. '1-3').",
    )
    parser.add_argument("--input", "-i", type=str, default=None, help="Path to source document (.pdf, .epub, .docx).")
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
        help="Destination output path (.pdf, .epub, or .typ; NEVER overwrites source file).",
    )
    parser.add_argument(
        "--output-format",
        choices=("pdf", "epub", "typst"),
        default=None,
        help="Explicit output format (`pdf`, `epub`, or `typst`). Must match --output extension when both are given.",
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
        "--pdf-mode",
        choices=("text", "ocr", "auto"),
        default=None,
        help="PDF extraction mode: text (digital only -> --ocr off), ocr (force OCR), auto (default).",
    )
    parser.add_argument(
        "--ocr",
        choices=("auto", "force", "off"),
        default=None,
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
        "--collision",
        choices=("resume", "skip", "overwrite"),
        default=None,
        help="Collision policy when output file or progress DB already exists (`resume`, `skip`, `overwrite`).",
    )
    parser.add_argument(
        "--cache-action",
        choices=("continue", "archive-and-fresh", "reset"),
        default=None,
        help="Explicit cache action when an existing progress DB is present (`continue` on exact match only, `archive-and-fresh`, or `reset`).",
    )
    parser.add_argument(
        "--layout-mode",
        choices=("preserve-slide", "a4-reflow", "images-separate"),
        default=None,
        help="Slide/landscape layout mode (`preserve-slide`, `a4-reflow`, `images-separate`). Required interactively when a slide deck is detected.",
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
        help="Use compact core prompt (~350-450 token) instead of sending full STYLE.md every chunk.",
    )
    parser.add_argument(
        "--no-dedupe",
        action="store_true",
        help="Disable SQLite hash deduplication of identical repeated blocks.",
    )
    parser.add_argument(
        "--intake",
        action="store_true",
        help="Inspect request & print grouped 6-slot clarifying questions without translating unless confirmed.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run 6-slot validation, persist `.mmxlate/manifest.json` with plan_hash, and stop before extraction/translation.",
    )
    parser.add_argument(
        "--confirm-plan",
        type=str,
        default=None,
        help="HITL confirmation hash (prefix >=12 hex chars of plan_hash_full) authorizing execution of the dry-run plan.",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Optional manifest JSON path (defaults to `<repo_or_workspace>/.mmxlate/manifest.json`).",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Auto-confirm proposed safe defaults (including default output path when slots are unambiguous).",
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


def _merge_translation_dicts(dicts: list[dict[str, Any]]) -> dict[str, Any]:
    if len(dicts) == 1:
        return dicts[0]
    merged = dict(dicts[-1])
    merged["chapters_requested"] = []
    merged["chapters_reused"] = []
    merged["changed_terms"] = []
    merged["affected_chapters"] = []
    merged["warnings"] = []
    merged["chapter_statuses"] = {}
    sum_keys = (
        "total_blocks_in_scope",
        "cache_hit_blocks",
        "deduped_blocks",
        "invalidated_blocks",
        "style_invalidated",
        "glossary_invalidated",
        "config_invalidated",
        "newly_translated",
        "skipped_blocks",
        "failed_blocks",
        "needs_review_blocks",
        "ocr_blocks_translated",
        "manual_review_blocks",
        "chunks_planned",
        "chunks_processed",
        "chunks_failed",
        "model_calls",
        "retries_performed",
    )
    for k in sum_keys:
        merged[k] = sum(int(d.get(k, 0) or 0) for d in dicts)
    merged["interrupted"] = any(bool(d.get("interrupted", False)) for d in dicts)
    for d in dicts:
        for list_k in ("chapters_requested", "chapters_reused", "changed_terms", "affected_chapters", "warnings"):
            for item in d.get(list_k) or []:
                if item not in merged[list_k]:
                    merged[list_k].append(item)
        merged["chapter_statuses"].update(d.get("chapter_statuses") or {})
    return merged


def _build_scoped_ir(ir: DocumentIR, chapter_ids: list[str]) -> DocumentIR:
    allowed = set(chapter_ids)
    return DocumentIR(
        doc_id=ir.doc_id,
        source_path=ir.source_path,
        source_sha256=ir.source_sha256,
        source_format=ir.source_format,
        pdf_classification=ir.pdf_classification,
        title=ir.title,
        translated_title=ir.translated_title,
        page_count=ir.page_count,
        chapters=[c for c in ir.chapters if c.chapter_id in allowed],
        blocks=[b for b in ir.blocks if b.chapter_id in allowed],
        metadata=dict(ir.metadata or {}),
    )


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
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    workspace = Path(args.workspace).expanduser().resolve()
    reports_dir = workspace / "reports"
    style_path = Path(args.style).expanduser().resolve()
    glossary_path = Path(args.glossary).expanduser().resolve()
    override_glossary_path = (
        Path(args.override_glossary).expanduser().resolve() if args.override_glossary else None
    )
    manifest_path = resolve_manifest_path(
        workspace=workspace,
        manifest_path=args.manifest,
        repo_root=REPO_ROOT,
    )

    explicit_reg_for_intake = (
        args.register if args.register != "Clear, informative, natural Burmese" else None
    )

    # Step 0: Read-only inspection + 6-slot Intent & HITL Dry-Run Gate (0 extraction writes, 0 model calls)
    insp_report: dict[str, Any] | None = None
    ir_preview: DocumentIR | None = None
    ch_res_preview: dict[str, Any] | None = None

    if args.input:
        src_probe = Path(args.input).expanduser()
        if src_probe.exists() and src_probe.is_file() and src_probe.suffix.lower() in SUPPORTED_EXTENSIONS:
            try:
                doc_parser = get_parser(args.input)
                insp_report = normalize_inspection_report(doc_parser.inspect(args.input))
            except Exception:
                insp_report = None
    elif args.db:
        db_probe = Path(args.db).expanduser().resolve()
        if db_probe.exists() and db_probe.is_file():
            with StateStore(db_probe) as store:
                ir_preview = store.load_document()
                if args.chapter and not args.scope and not args.pages:
                    ch_res_preview = store.resolve_chapter_selector(args.chapter)

    output_candidate = args.output
    if args.yes and not output_candidate and args.adapter != "batch-export":
        prelim_plan = build_intake_plan(
            source_path=args.input or (ir_preview.source_path if ir_preview else None),
            inspection_report=insp_report,
            ir=ir_preview,
            output_path=None,
            output_format=args.output_format,
            mode=args.mode,
            chapter=args.chapter,
            chapter_resolution=ch_res_preview,
            explicit_tone=args.tone,
            explicit_register=explicit_reg_for_intake,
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
            workspace_dir=workspace,
            db_path=args.db,
            doc_id=args.doc_id,
            adapter=args.adapter,
            require_output=True,
            manifest_path=manifest_path,
        )
        output_candidate = (prelim_plan.get("proposed_defaults") or {}).get("output_path")

    intake_plan = build_intake_plan(
        source_path=args.input,
        inspection_report=insp_report,
        ir=ir_preview,
        output_path=output_candidate,
        output_format=args.output_format,
        mode=args.mode,
        chapter=args.chapter,
        chapter_resolution=ch_res_preview,
        explicit_tone=args.tone,
        explicit_register=explicit_reg_for_intake,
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
        workspace_dir=workspace,
        db_path=args.db,
        doc_id=args.doc_id,
        adapter=args.adapter,
        require_output=(args.adapter != "batch-export"),
        manifest_path=manifest_path,
    )

    is_pure_intake = bool(args.intake and not args.dry_run and not args.yes and not args.confirm_plan)
    if is_pure_intake:
        payload = {
            **intake_plan,
            "status": "slots_incomplete" if not intake_plan["slots_ready"] else "intake_awaiting_confirmation",
            "manifest_written": False,
            "manifest_path": None,
        }
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(format_intake_prompt(intake_plan))
        return EXIT_SLOTS_INCOMPLETE if not intake_plan["slots_ready"] else EXIT_AWAITING_CONFIRMATION

    saved_manifest, run_id = save_manifest_run(
        manifest_path,
        plan=intake_plan,
        status=intake_plan["gate_status"],
        db_path=intake_plan.get("db_path"),
        doc_id=intake_plan.get("doc_id"),
    )

    if not intake_plan["slots_ready"]:
        payload = {
            **intake_plan,
            "status": "slots_incomplete",
            "manifest_path": str(saved_manifest),
            "run_id": run_id,
        }
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(format_intake_prompt(intake_plan), file=sys.stderr)
            print(f"Manifest saved: {saved_manifest}", file=sys.stderr)
        return EXIT_SLOTS_INCOMPLETE

    if args.dry_run:
        payload = {
            **intake_plan,
            "status": "dry_run_awaiting_confirmation",
            "manifest_path": str(saved_manifest),
            "run_id": run_id,
        }
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(format_intake_prompt(intake_plan))
            print(f"Manifest saved: {saved_manifest}")
        return EXIT_AWAITING_CONFIRMATION

    auth = verify_plan_confirmation(
        intake_plan,
        confirm_plan=args.confirm_plan,
        auto_confirm=args.yes,
    )
    if not auth["authorized"]:
        save_manifest_run(
            saved_manifest,
            plan=intake_plan,
            status=auth["reason"],
            run_id=run_id,
            db_path=intake_plan.get("db_path"),
            doc_id=intake_plan.get("doc_id"),
        )
        payload = {
            **intake_plan,
            "status": auth["reason"],
            "confirmation": auth,
            "manifest_path": str(saved_manifest),
            "run_id": run_id,
        }
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(format_intake_prompt(intake_plan), file=sys.stderr)
            if auth["reason"] == "plan_hash_mismatch":
                print(
                    f"ERROR: --confirm-plan {args.confirm_plan!r} does not match plan hash {intake_plan['plan_hash']}.",
                    file=sys.stderr,
                )
            else:
                print(
                    f"Awaiting HITL confirmation. Re-run with --confirm-plan {intake_plan['plan_hash']} (or --yes).",
                    file=sys.stderr,
                )
            print(f"Manifest saved: {saved_manifest}", file=sys.stderr)
        return int(auth["exit_code"])

    save_manifest_run(
        saved_manifest,
        plan=intake_plan,
        status="confirmed",
        run_id=run_id,
        db_path=intake_plan.get("db_path"),
        doc_id=intake_plan.get("doc_id"),
        confirmed=True,
        confirmed_by=auth["confirmed_by"],
    )

    slots = intake_plan["slots"]
    effective_output_path: str | None = slots["output_path"].get("output_path")
    effective_output_format: str = str(slots["output_path"].get("output_format") or "pdf")
    effective_ocr_mode: str = str(slots["pdf_mode"].get("parser_ocr_mode") or "auto")
    effective_collision: str = str(slots["collision"].get("value") or "resume")
    effective_cache_action: str | None = slots["collision"].get("cache_action")
    effective_layout_mode: str | None = (slots.get("layout_mode") or {}).get("value")
    matched_chapter_ids: list[str] = list(slots["scope"].get("chapter_ids") or [])
    scope_effective_mode = str(slots["scope"].get("effective_mode") or "")
    mode = "chapter" if scope_effective_mode == "chapter" else "full-book"

    # Respect `skip` policy cleanly before any extraction or translation writes when output exists
    if (
        effective_collision == "skip"
        and effective_output_path
        and Path(effective_output_path).exists()
        and args.adapter != "batch-export"
    ):
        existing_sha = compute_sha256(Path(effective_output_path))
        save_manifest_run(
            saved_manifest,
            plan=intake_plan,
            status="skipped",
            run_id=run_id,
            db_path=intake_plan.get("db_path"),
            doc_id=intake_plan.get("doc_id"),
            confirmed=True,
            confirmed_by=auth["confirmed_by"],
            output_sha256=existing_sha,
        )
        skip_payload = {
            "status": "skipped_existing_output",
            "mode": mode,
            "doc_id": intake_plan.get("doc_id"),
            "db_path": intake_plan.get("db_path"),
            "output_path": effective_output_path,
            "output_format": effective_output_format,
            "output_sha256": existing_sha,
            "collision": effective_collision,
            "delivery_action": "skipped",
            "plan_hash": intake_plan.get("plan_hash"),
            "manifest_path": str(saved_manifest),
            "run_id": run_id,
        }
        if args.json:
            print(json.dumps(skip_payload, indent=2, ensure_ascii=False))
        else:
            print(f"Skipped existing output ({effective_collision}): {effective_output_path}")
        return 0

    archived_record: dict[str, Any] | None = None
    candidate_db_for_action: Path | None = (
        Path(args.db).expanduser().resolve()
        if args.db
        else (
            Path(intake_plan["db_path"]).expanduser().resolve()
            if intake_plan.get("db_path")
            else None
        )
    )
    if (
        effective_cache_action in {"archive-and-fresh", "reset"}
        and not args.input
        and candidate_db_for_action is not None
        and candidate_db_for_action.exists()
    ):
        err_msg = f"`--cache-action {effective_cache_action}` requires `--input <source>` to rebuild a fresh progress DB."
        if args.json:
            print(json.dumps({**intake_plan, "status": "input_required_for_fresh_cache", "error": err_msg}, indent=2, ensure_ascii=False))
        else:
            print(f"ERROR: {err_msg}", file=sys.stderr)
        return EXIT_SLOTS_INCOMPLETE

    if (
        effective_cache_action == "archive-and-fresh"
        and args.input
        and candidate_db_for_action is not None
        and candidate_db_for_action.exists()
    ):
        archived_record = archive_progress_db(
            candidate_db_for_action,
            archive_dir=saved_manifest.parent / "archive",
            doc_id=intake_plan.get("doc_id"),
            fingerprint=(intake_plan.get("cache_fingerprint") or {}).get("stored"),
            reason="archive-and-fresh",
        )
        save_manifest_run(
            saved_manifest,
            plan=intake_plan,
            status="archived_db",
            run_id=run_id,
            db_path=candidate_db_for_action,
            doc_id=intake_plan.get("doc_id"),
            confirmed=True,
            confirmed_by=auth["confirmed_by"],
            archive_record=archived_record,
        )
    elif (
        effective_cache_action == "reset"
        and args.input
        and candidate_db_for_action is not None
        and candidate_db_for_action.exists()
    ):
        reset_progress_db(candidate_db_for_action)

    reports_dir.mkdir(parents=True, exist_ok=True)
    upsert_info: dict[str, Any] = {}
    chapter_detection: dict[str, Any] = {}
    ocr_summary: dict[str, Any] | None = None
    source_sha256 = ""
    extracted_block_map_hash = ""
    extracted_extractor_version = ""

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
                ocr_mode=effective_ocr_mode,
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
        extracted_block_map_hash = compute_block_map_hash(ir.blocks)
        extracted_extractor_version = (
            normalize_extractor_version((ir.metadata or {}).get("parser_version"), ir.source_format)
            or get_current_extractor_version(ir.source_format)
        )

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

        if (
            db_path.exists()
            and effective_collision == "resume"
            and effective_cache_action not in {"archive-and-fresh", "reset"}
        ):
            live_fp = compute_current_fingerprint(
                source_sha256=ir.source_sha256,
                source_format=ir.source_format,
                glossary_path=glossary_path,
                override_glossary_path=override_glossary_path,
                tone_profile=intake_plan.get("resolved_tone"),
                block_map_hash=extracted_block_map_hash,
                extractor_version=extracted_extractor_version,
                layout_mode=effective_layout_mode,
            )
            existing_db_state = inspect_existing_db_state(
                db_path,
                manifest_data=load_manifest(saved_manifest),
                doc_id=ir.doc_id,
            )
            live_cmp = compare_cache_fingerprints(live_fp, existing_db_state)
            if live_cmp["has_existing_state"] and not live_cmp["exact_match"]:
                save_manifest_run(
                    saved_manifest,
                    plan=intake_plan,
                    status="cache_fingerprint_mismatch",
                    run_id=run_id,
                    db_path=db_path,
                    doc_id=ir.doc_id,
                )
                mismatch_payload = {
                    **intake_plan,
                    "status": "cache_fingerprint_mismatch",
                    "gate_status": "slots_incomplete",
                    "exit_code": EXIT_SLOTS_INCOMPLETE,
                    "cache_fingerprint": live_cmp,
                    "choices": ["archive-and-fresh", "reset"],
                    "manifest_path": str(saved_manifest),
                    "run_id": run_id,
                }
                if args.json:
                    print(json.dumps(mismatch_payload, indent=2, ensure_ascii=False))
                else:
                    print(
                        "ERROR: Silent `--collision resume` blocked after extraction: "
                        f"fingerprint mismatch on {live_cmp['mismatched_fields']}. "
                        "Choose `--cache-action archive-and-fresh` or `--cache-action reset`.",
                        file=sys.stderr,
                    )
                return EXIT_SLOTS_INCOMPLETE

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
            loaded_doc = store.load_document()
            loaded_meta = loaded_doc.metadata or {}
            ocr_summary = loaded_meta.get("ocr_summary")
            extracted_block_map_hash = compute_block_map_hash(loaded_doc.blocks)
            extracted_extractor_version = (
                normalize_extractor_version(loaded_meta.get("parser_version"), loaded_doc.source_format)
                or get_current_extractor_version(loaded_doc.source_format)
            )

    # Step 2: Resolve chapter selector(s) in SQLite StateStore
    resolved_chapter_id: str | None = None
    with StateStore(db_path) as store:
        all_chapters = store.get_chapters()
        chapters_total = len(all_chapters)
        known_ids = {c.chapter_id for c in all_chapters}
        if matched_chapter_ids:
            missing_ids = [cid for cid in matched_chapter_ids if cid not in known_ids]
            if missing_ids:
                print(f"ERROR: Resolved chapter IDs missing in DB: {missing_ids}", file=sys.stderr)
                return EXIT_SLOTS_INCOMPLETE
            if len(matched_chapter_ids) == 1:
                resolved_chapter_id = matched_chapter_ids[0]
        elif mode == "chapter":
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
                return EXIT_SLOTS_INCOMPLETE
            resolved_chapter_id = res["chapter"].chapter_id
            matched_chapter_ids = [resolved_chapter_id]

    is_subset_chapters = 1 < len(matched_chapter_ids) < chapters_total
    effective_force = bool(args.force or effective_collision == "overwrite")

    # Step 3: Sequential chapter-by-chapter translation (with cache reuse + selective invalidation)
    def _run_translator(chapter_id_arg: str | None, run_mode: str, batch_path: Path | None) -> dict[str, Any]:
        t_cfg = TranslationConfig(
            db_path=db_path,
            style_path=style_path,
            glossary_path=glossary_path,
            override_glossary_path=override_glossary_path,
            reports_dir=reports_dir,
            mode=run_mode,
            adapter_name=args.adapter,
            cli_cmd=args.cli_cmd,
            model=args.model,
            effort=args.effort,
            chapter_id=chapter_id_arg,
            force=effective_force,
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
            batch_file=batch_path,
            timeout_seconds=args.timeout,
        )
        return DocumentTranslator(t_cfg).run().to_dict()

    try:
        base_batch_file = Path(args.batch_file).expanduser().resolve() if args.batch_file else None
        if is_subset_chapters:
            if args.adapter == "batch-export":
                per_ch_dicts: list[dict[str, Any]] = []
                combined_chunks: list[Any] = []
                merged_payload: dict[str, Any] = {}
                for cid in matched_chapter_ids:
                    sub_batch = reports_dir / f"{intake_plan.get('doc_id') or 'doc'}_{cid}_prompts.json"
                    d = _run_translator(cid, "chapter", sub_batch)
                    per_ch_dicts.append(d)
                    exp_p = Path(d["batch_export_path"])
                    exp_data = json.loads(exp_p.read_text(encoding="utf-8"))
                    if not merged_payload:
                        merged_payload = dict(exp_data)
                    combined_chunks.extend(exp_data.get("chunks") or [])
                merged_payload["chunks"] = combined_chunks
                merged_payload["chunk_count"] = len(combined_chunks)
                target_batch = base_batch_file or (reports_dir / f"{per_ch_dicts[0]['doc_id']}_prompts.json")
                target_batch.parent.mkdir(parents=True, exist_ok=True)
                target_batch.write_text(json.dumps(merged_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                t_dict = _merge_translation_dicts(per_ch_dicts)
                t_dict["batch_export_path"] = str(target_batch)
            else:
                t_dict = _merge_translation_dicts(
                    [_run_translator(cid, "chapter", base_batch_file) for cid in matched_chapter_ids]
                )
        elif resolved_chapter_id:
            t_dict = _run_translator(resolved_chapter_id, "chapter", base_batch_file)
        else:
            t_dict = _run_translator(None, "full-book", base_batch_file)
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
        return EXIT_SLOTS_INCOMPLETE

    total_invalidated = int(t_dict.get("invalidated_blocks", 0)) + int(
        upsert_info.get("invalidated_blocks", 0)
    )
    resolved_doc_id = str(t_dict.get("doc_id") or intake_plan.get("doc_id") or "")
    run_fingerprint = compute_current_fingerprint(
        source_sha256=source_sha256,
        source_format=intake_plan.get("source_format"),
        glossary_path=glossary_path,
        override_glossary_path=override_glossary_path,
        glossary_hash=str(t_dict.get("glossary_sha256") or "") or None,
        tone_profile=t_dict.get("tone_profile") or intake_plan.get("resolved_tone"),
        block_map_hash=extracted_block_map_hash or None,
        extractor_version=extracted_extractor_version or None,
        layout_mode=effective_layout_mode,
    )

    # For batch-export, stop after exporting prompts (no output rebuild yet)
    if args.adapter == "batch-export":
        save_manifest_run(
            saved_manifest,
            plan=intake_plan,
            status="batch_exported",
            run_id=run_id,
            db_path=db_path,
            doc_id=resolved_doc_id,
            confirmed=True,
            confirmed_by=auth["confirmed_by"],
            fingerprint=run_fingerprint,
            lifecycle_state="batch_exported",
            archive_record=archived_record,
        )
        result_payload = {
            "status": "batch_exported",
            "mode": mode,
            "doc_id": resolved_doc_id,
            "db_path": str(db_path),
            "batch_export_path": t_dict.get("batch_export_path"),
            "chapters_total": chapters_total,
            "chapters_reused": t_dict.get("chapters_reused", []),
            "cache_hit_blocks": t_dict.get("cache_hit_blocks", 0),
            "invalidated_blocks": total_invalidated,
            "changed_terms": t_dict.get("changed_terms", []),
            "source_sha256": source_sha256,
            "ocr_summary": ocr_summary,
            "translation": t_dict,
            "cache_action": effective_cache_action,
            "archived_db": archived_record["archived_db_path"] if archived_record else None,
            "plan_hash": intake_plan.get("plan_hash"),
            "manifest_path": str(saved_manifest),
            "run_id": run_id,
        }
        if args.json:
            print(json.dumps(result_payload, indent=2, ensure_ascii=False))
        else:
            print(f"Batch prompts exported to: {t_dict.get('batch_export_path')}")
        return 0

    assert effective_output_path is not None

    # Load IR & check completeness before rebuilding output
    with StateStore(db_path) as store:
        ir = store.load_document()
        if is_subset_chapters:
            export_ir = _build_scoped_ir(ir, matched_chapter_ids)
            export_chapter_id: str | None = None
            active_notes = (
                [
                    n
                    for n in store.get_translation_notes(include_dismissed=False)
                    if n.get("chapter_id") in set(matched_chapter_ids)
                ]
                if args.notes_mode != "none"
                else []
            )
        else:
            export_ir = ir
            export_chapter_id = resolved_chapter_id if mode == "chapter" else None
            active_notes = (
                store.get_translation_notes(
                    chapter_id=export_chapter_id,
                    include_dismissed=False,
                )
                if args.notes_mode != "none"
                else []
            )

        exporter: Any = (
            EPUBExporter()
            if effective_output_format == "epub"
            else TypstPDFExporter(first_line_indent=args.first_line_indent)
        )
        comp_check = exporter._check_completeness(export_ir, chapter_id=export_chapter_id)

    if (not comp_check["is_complete"]) and (not args.allow_partial):
        final_status = "interrupted" if t_dict.get("interrupted") else "incomplete"
        save_manifest_run(
            saved_manifest,
            plan=intake_plan,
            status=final_status,
            run_id=run_id,
            db_path=db_path,
            doc_id=ir.doc_id,
            confirmed=True,
            confirmed_by=auth["confirmed_by"],
            fingerprint=run_fingerprint,
            lifecycle_state=final_status,
        )
        result_payload = {
            "status": final_status,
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
            "plan_hash": intake_plan.get("plan_hash"),
            "manifest_path": str(saved_manifest),
            "run_id": run_id,
        }
        if args.json:
            print(json.dumps(result_payload, indent=2, ensure_ascii=False))
        else:
            print(
                f"Translation paused/incomplete ({comp_check['incomplete_blocks']} unfinished block(s)); "
                "output rebuild skipped. Re-run to resume (or pass --retry-failed / --allow-partial).",
                file=sys.stderr,
            )
        return 0 if t_dict.get("interrupted") and t_dict.get("failed_blocks", 0) == 0 else 1

    # Step 4: Rebuild output (EPUB 3, Typst source, or Typst PDF) + atomic collision-checked delivery
    try:
        if effective_output_format == "epub":
            export_res = exporter.export_epub(
                ir=export_ir,
                output_path=effective_output_path,
                workspace_dir=workspace,
                chapter_id=export_chapter_id,
                allow_partial=args.allow_partial,
                translation_notes=active_notes,
                notes_mode=args.notes_mode,
                collision=effective_collision,
            )
            chapter_outputs: list[dict[str, Any]] = []
        elif effective_output_format == "typst":
            export_res = exporter.export_typst(
                ir=export_ir,
                output_path=effective_output_path,
                workspace_dir=workspace,
                chapter_id=export_chapter_id,
                allow_partial=args.allow_partial,
                translation_notes=active_notes,
                notes_mode=args.notes_mode,
                collision=effective_collision,
                layout_mode=effective_layout_mode,
            )
            chapter_outputs = []
        else:
            export_res = exporter.export_pdf(
                ir=export_ir,
                output_path=effective_output_path,
                workspace_dir=workspace,
                chapter_id=export_chapter_id,
                keep_typ=args.keep_typ,
                allow_partial=args.allow_partial,
                emit_chapters=(args.emit_chapters and mode == "full-book"),
                translation_notes=active_notes,
                notes_mode=args.notes_mode,
                collision=effective_collision,
                layout_mode=effective_layout_mode,
            )
            chapter_outputs = export_res.chapter_pdfs
    except IncompleteTranslationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 3

    scope_label = (
        resolved_chapter_id
        if mode == "chapter" and resolved_chapter_id
        else (",".join(matched_chapter_ids) if is_subset_chapters else "full_document")
    )
    with StateStore(db_path) as store:
        store.record_output(
            scope=scope_label,
            output_path=str(export_res.output_pdf_path),
            sha256=export_res.sha256,
        )
        for ch_pdf in chapter_outputs:
            store.record_output(
                scope=ch_pdf["chapter_id"],
                output_path=str(ch_pdf["pdf_path"]),
                sha256=ch_pdf["sha256"],
            )

    if effective_output_format == "typst":
        save_manifest_run(
            saved_manifest,
            plan=intake_plan,
            status="typst_exported",
            run_id=run_id,
            db_path=db_path,
            doc_id=ir.doc_id,
            confirmed=True,
            confirmed_by=auth["confirmed_by"],
            output_sha256=export_res.sha256,
            fingerprint=run_fingerprint,
            lifecycle_state="typst_exported",
        )
        typst_payload = {
            "status": "typst_exported",
            "mode": mode,
            "scope": scope_label,
            "doc_id": ir.doc_id,
            "db_path": str(db_path),
            "output_path": str(export_res.output_pdf_path),
            "output_format": "typst",
            "layout_mode": export_res.layout_mode,
            "output_sha256": export_res.sha256,
            "collision": effective_collision,
            "cache_action": effective_cache_action,
            "archived_db": archived_record["archived_db_path"] if archived_record else None,
            "delivery_action": export_res.delivery_action,
            "blocks_rendered": export_res.blocks_rendered,
            "plan_hash": intake_plan.get("plan_hash"),
            "manifest_path": str(saved_manifest),
            "run_id": run_id,
            "translation": t_dict,
        }
        if args.json:
            print(json.dumps(typst_payload, indent=2, ensure_ascii=False))
        else:
            print(f"Typst source exported to: {export_res.output_pdf_path} (SHA-256: {export_res.sha256})")
        return 0 if t_dict.get("failed_blocks", 0) == 0 else 1

    # Step 5: Mandatory QA validation
    qa_json_path: Path | None = None
    qa_md_path: Path | None = None
    if is_subset_chapters:
        qa_reports: list[dict[str, Any]] = []
        for cid in matched_chapter_ids:
            rep, j_p, m_p = run_qa_validate(
                db_path=db_path,
                pdf_path=None,
                report_out=args.report_out or str(reports_dir),
                scope=f"chapter:{cid}",
                chapter_selector=cid,
                glossary_path=glossary_path,
                override_glossary_path=override_glossary_path,
            )
            qa_reports.append(rep)
            qa_json_path, qa_md_path = j_p, m_p
        if effective_output_format == "epub":
            rend = check_epub_rendering(epub_path=export_res.output_pdf_path, doc=export_ir, chapter_id=None)
        else:
            rend = check_rendering(pdf_path=export_res.output_pdf_path, doc=export_ir, chapter_id=None)
        statuses = [r.get("validation_status", "unknown") for r in qa_reports] + [rend.get("status", "unknown")]
        agg_status = "failed" if "failed" in statuses else ("warning" if "warning" in statuses else "passed")
        qa_report = {
            "validation_status": agg_status,
            "full_completion": all(bool(r.get("full_completion")) for r in qa_reports) and agg_status != "failed",
        }
    else:
        qa_report, qa_json_path, qa_md_path = run_qa_validate(
            db_path=db_path,
            pdf_path=export_res.output_pdf_path,
            report_out=args.report_out or str(reports_dir),
            scope=f"chapter:{resolved_chapter_id}" if mode == "chapter" and resolved_chapter_id else "document",
            chapter_selector=resolved_chapter_id if mode == "chapter" else None,
            glossary_path=glossary_path,
            override_glossary_path=override_glossary_path,
        )

    final_val_status = str(qa_report.get("validation_status", "unknown"))
    save_manifest_run(
        saved_manifest,
        plan=intake_plan,
        status=final_val_status,
        run_id=run_id,
        db_path=db_path,
        doc_id=ir.doc_id,
        confirmed=True,
        confirmed_by=auth["confirmed_by"],
        output_sha256=export_res.sha256,
        fingerprint=run_fingerprint,
        lifecycle_state="qa_passed" if final_val_status in {"passed", "warning"} else "exported",
    )

    # Step 6: Structured final metrics
    final_payload = {
        "status": final_val_status,
        "mode": mode,
        "scope": scope_label,
        "doc_id": ir.doc_id,
        "db_path": str(db_path),
        "cache_action": effective_cache_action,
        "archived_db": archived_record["archived_db_path"] if archived_record else None,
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
        "output_format": effective_output_format,
        "layout_mode": getattr(export_res, "layout_mode", effective_layout_mode or "a4-reflow"),
        "collision": effective_collision,
        "delivery_action": export_res.delivery_action,
        "chapter_pdfs": chapter_outputs,
        "source_sha256": source_sha256,
        "output_sha256": export_res.sha256,
        "style_sha256": t_dict.get("style_sha256", ""),
        "glossary_sha256": t_dict.get("glossary_sha256", ""),
        "validation_status": final_val_status,
        "full_completion": qa_report.get("full_completion", False),
        "qa_report_json": str(qa_json_path) if qa_json_path else None,
        "qa_report_md": str(qa_md_path) if qa_md_path else None,
        "chapter_detection": chapter_detection,
        "ocr_summary": ocr_summary,
        "upsert": upsert_info,
        "plan_hash": intake_plan.get("plan_hash"),
        "manifest_path": str(saved_manifest),
        "run_id": run_id,
    }

    if args.json:
        print(json.dumps(final_payload, indent=2, ensure_ascii=False))
    else:
        print("=" * 68)
        print(f"Agy Document Translator ({mode}: {scope_label}) — {final_val_status.upper()}")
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
        print(f"Output ({effective_output_format}):      {export_res.output_pdf_path}")
        print(f"Output SHA-256:     {export_res.sha256}")
        if export_res.chapter_pdfs:
            print(f"Chapter PDFs:       {len(export_res.chapter_pdfs)} emitted")
        if qa_md_path:
            print(f"QA Report:          {qa_md_path}")

    return 0 if final_val_status != "failed" and t_dict.get("failed_blocks", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
