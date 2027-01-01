#!/usr/bin/env python3
"""CLI entrypoint for resumable, context-aware document translation (Phase 2).

Examples:
    python3 scripts/translate_document.py --db workspace/progress/doc.db --mode full-book
    python3 scripts/translate_document.py --db workspace/progress/doc.db --mode chapter --chapter 2
    python3 scripts/translate_document.py --db workspace/progress/doc.db --chapter "Chapter 2" --json
    python3 scripts/translate_document.py --db workspace/progress/doc.db --retry-failed --json
    python3 scripts/translate_document.py --db workspace/progress/doc.db --max-chunks 2 --json
    python3 scripts/translate_document.py --db workspace/progress/doc.db --adapter batch-export --batch-file workspace/temp/prompts.json
    python3 scripts/translate_document.py --db workspace/progress/doc.db --adapter batch-import --batch-file workspace/temp/responses.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.cache_guard import compute_block_map_hash, compute_current_fingerprint
from engine.context_manager import DEFAULT_STYLE_PATH
from engine.intake import (
    EXIT_SLOTS_INCOMPLETE,
    build_intake_plan,
    format_intake_prompt,
    resolve_manifest_path,
    save_manifest_run,
    verify_plan_confirmation,
)
from engine.ir import StateStore
from engine.translator import ChapterSelectionError, DocumentTranslator, TranslationConfig


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Translate extracted DocumentIR blocks in SQLite into natural Unicode Burmese."
    )
    parser.add_argument(
        "--db",
        required=True,
        type=Path,
        help="Path to SQLite progress database (workspace/progress/<doc_id>.db).",
    )
    parser.add_argument(
        "--mode",
        choices=["chapter", "full-book"],
        default=None,
        help="Translation mode: 'chapter' (requires --chapter) or 'full-book' (default).",
    )
    parser.add_argument(
        "--chapter",
        default=None,
        help="Chapter selector (chapter_id, 1-based chapter number, or chapter title/name).",
    )
    parser.add_argument(
        "--adapter",
        choices=["agy", "claude", "codex", "gemini", "cli", "openai", "batch-export", "batch-import"],
        default="agy",
        help="Translation adapter backend (default: agy).",
    )
    parser.add_argument(
        "--cli-cmd",
        default=None,
        help="Custom CLI command template when using --adapter cli (or set MMXLATE_CLI_CMD).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional model name passed to the adapter.",
    )
    parser.add_argument(
        "--effort",
        default=None,
        choices=["low", "medium", "high", "xhigh", "max"],
        help="Optional reasoning effort for Agy CLI adapter.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-translate blocks even if already marked translated or chapter is cached.",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Retry ONLY failed/needs_review blocks without re-translating translated blocks.",
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=None,
        help="Optional limit on number of chunks to process in this invocation.",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=3500,
        help="Soft character budget per semantic chunk (default: 3500).",
    )
    parser.add_argument(
        "--max-blocks",
        type=int,
        default=12,
        help="Maximum blocks per semantic chunk (default: 12).",
    )
    parser.add_argument(
        "--style",
        type=Path,
        default=DEFAULT_STYLE_PATH,
        help="Path to STYLE.md (mandatory before every run).",
    )
    parser.add_argument(
        "--glossary",
        type=Path,
        default=REPO_ROOT / "config" / "glossary.json",
        help="Path to base glossary JSON.",
    )
    parser.add_argument(
        "--override-glossary",
        type=Path,
        default=None,
        help="Optional project-specific override glossary JSON.",
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=REPO_ROOT / "schemas" / "translation_chunk_response.json",
        help="Path to translation chunk response JSON schema.",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=REPO_ROOT / "workspace" / "reports",
        help="Directory for unresolved terms reports and default batch files.",
    )
    parser.add_argument(
        "--batch-file",
        type=Path,
        default=None,
        help="Output JSON path for batch-export or input JSON path for batch-import.",
    )
    parser.add_argument(
        "--register",
        default="Clear, informative, natural Burmese",
        help="Target tone/register per STYLE.md Section 2.",
    )
    parser.add_argument(
        "--tone",
        default=None,
        help="Tone preset ID (e.g. textbook_tutorial, academic_paper, technical_manual) or custom tone description.",
    )
    parser.add_argument(
        "--doc-type",
        default=None,
        help="Optional explicit document type override for auto tone selection.",
    )
    reg_grp = parser.add_mutually_exclusive_group()
    reg_grp.add_argument(
        "--mixed-register",
        dest="mixed_register",
        action="store_true",
        default=None,
        help="Enable mixed-register differentiation (accessible prose + formal math/definitions).",
    )
    reg_grp.add_argument(
        "--no-mixed-register",
        dest="mixed_register",
        action="store_false",
        help="Use uniform register across all blocks.",
    )
    parser.add_argument(
        "--compact-prompt",
        action="store_true",
        help="Use concise ~350-450 token core prompt instead of embedding full STYLE.md on every chunk.",
    )
    parser.add_argument(
        "--notes-overrides",
        type=Path,
        default=None,
        help="Optional JSON file overriding/dismissing/confirming Translation Notes.",
    )
    parser.add_argument(
        "--no-dedupe",
        action="store_true",
        help="Disable SQLite hash deduplication of identical repeated blocks.",
    )
    parser.add_argument(
        "--intake",
        action="store_true",
        help="Show grouped interactive intake / 6-slot clarification check before translating (unless --yes).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate slots, persist `.mmxlate/manifest.json`, and exit without translating.",
    )
    parser.add_argument(
        "--confirm-plan",
        default=None,
        help="Confirm a dry-run plan hash before executing translation.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional path to `.mmxlate/manifest.json`.",
    )
    parser.add_argument("--scope", default=None, help="Scope (`all`, chapter selector, or range) for intake.")
    parser.add_argument("--output", "-o", default=None, help="Optional output path for intake/format validation.")
    parser.add_argument(
        "--output-format",
        choices=("pdf", "epub", "typst"),
        default=None,
        help="Optional output format (`pdf`, `epub`, `typst`) for intake validation.",
    )
    parser.add_argument(
        "--pdf-mode",
        choices=("text", "ocr", "auto"),
        default=None,
        help="PDF mode (`text`, `ocr`, `auto`) for intake validation.",
    )
    parser.add_argument(
        "--collision",
        choices=("resume", "skip", "overwrite"),
        default=None,
        help="Collision policy (`resume`, `skip`, `overwrite`) for intake/execution.",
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
        help="Slide/landscape layout mode (`preserve-slide`, `a4-reflow`, `images-separate`).",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Auto-confirm intake defaults cleanly for non-interactive execution.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=180,
        help="Per-chunk timeout in seconds (default: 180).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Print final translation summary as JSON.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging.",
    )
    return parser.parse_args(argv)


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

    mode = args.mode or ("chapter" if args.chapter else "full-book")

    plan = None
    m_path = None
    run_id_for_manifest: str | None = None

    if args.intake or args.dry_run or args.confirm_plan:
        if not args.db.exists():
            msg = f"SQLite progress DB not found: {args.db}"
            if args.json_output:
                print(json.dumps({"status": "error", "error": msg}, ensure_ascii=False, indent=2))
            else:
                print(f"ERROR: {msg}", file=sys.stderr)
            return EXIT_SLOTS_INCOMPLETE
        with StateStore(args.db) as store:
            ir_doc = store.load_document()
            ch_res = (
                store.resolve_chapter_selector(args.chapter)
                if args.chapter and not args.scope
                else None
            )
        m_path = resolve_manifest_path(
            workspace=args.db.parent.parent if args.db.parent.name == "progress" else args.db.parent,
            manifest_path=args.manifest,
            repo_root=REPO_ROOT,
        )
        plan = build_intake_plan(
            source_path=ir_doc.source_path,
            ir=ir_doc,
            output_path=args.output,
            output_format=args.output_format,
            mode=args.mode,
            chapter=args.chapter,
            chapter_resolution=ch_res,
            explicit_tone=args.tone,
            explicit_register=(
                args.register
                if args.register != "Clear, informative, natural Burmese"
                else None
            ),
            explicit_doc_type=args.doc_type,
            mixed_register=args.mixed_register,
            pdf_mode=args.pdf_mode,
            scope=args.scope,
            collision=args.collision,
            cache_action=args.cache_action,
            layout_mode=args.layout_mode,
            glossary_path=args.glossary,
            override_glossary_path=args.override_glossary,
            db_path=args.db,
            require_output=bool(args.output or args.output_format),
            manifest_path=m_path,
            block_map_hash=compute_block_map_hash(ir_doc.blocks),
        )
        if args.dry_run:
            saved_m, run_id_for_manifest = save_manifest_run(
                m_path,
                plan=plan,
                status=plan["gate_status"],
                db_path=args.db,
                doc_id=ir_doc.doc_id,
            )
            plan["manifest_path"] = str(saved_m)
            plan["run_id"] = run_id_for_manifest
            plan["manifest_written"] = True
        else:
            plan["manifest_written"] = False

        if args.dry_run or (args.intake and not args.yes and not args.confirm_plan):
            if args.json_output:
                print(json.dumps(plan, ensure_ascii=False, indent=2))
            else:
                print(format_intake_prompt(plan))
            return int(plan.get("exit_code", EXIT_SLOTS_INCOMPLETE))

        auth = verify_plan_confirmation(
            plan,
            confirm_plan=args.confirm_plan,
            auto_confirm=args.yes,
        )
        if not auth["authorized"]:
            if args.json_output:
                print(
                    json.dumps(
                        {**plan, "status": auth["reason"], "confirmation": auth},
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            else:
                print(f"ERROR: Plan confirmation failed ({auth['reason']}).", file=sys.stderr)
            return int(auth["exit_code"])

        if args.manifest or args.confirm_plan:
            _, run_id_for_manifest = save_manifest_run(
                m_path,
                plan=plan,
                status="confirmed",
                run_id=run_id_for_manifest,
                db_path=args.db,
                doc_id=ir_doc.doc_id,
                confirmed=True,
                confirmed_by=auth["confirmed_by"],
            )

        scope_slot = (plan.get("slots") or {}).get("scope") or {}
        if scope_slot.get("effective_mode") == "chapter" and scope_slot.get("chapter_ids"):
            mode = "chapter"
            args.chapter = scope_slot["chapter_ids"][0]
        elif scope_slot.get("effective_mode") == "full-book":
            mode = "full-book"

    config = TranslationConfig(
        db_path=args.db,
        style_path=args.style,
        glossary_path=args.glossary,
        override_glossary_path=args.override_glossary,
        schema_path=args.schema,
        reports_dir=args.reports_dir,
        mode=mode,
        adapter_name=args.adapter,
        cli_cmd=args.cli_cmd,
        model=args.model,
        effort=args.effort,
        chapter_id=args.chapter,
        force=args.force,
        retry_failed=args.retry_failed,
        max_chunks=args.max_chunks,
        max_chars_per_chunk=args.max_chars,
        max_blocks_per_chunk=args.max_blocks,
        register=args.register,
        tone=args.tone,
        doc_type=args.doc_type,
        mixed_register=args.mixed_register,
        compact_prompt=args.compact_prompt,
        notes_overrides_path=args.notes_overrides,
        deduplicate_blocks=not args.no_dedupe,
        batch_file=args.batch_file,
        timeout_seconds=args.timeout,
    )

    try:
        translator = DocumentTranslator(config)
        summary = translator.run()
    except ChapterSelectionError as exc:
        if args.json_output:
            print(
                json.dumps(
                    {
                        "status": "chapter_selection_error",
                        "error": str(exc),
                        "resolution": exc.resolution,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
            candidates = exc.resolution.get("candidates") or exc.resolution.get("available") or []
            if candidates:
                label = "Candidates" if exc.resolution.get("status") == "ambiguous" else "Available chapters"
                print(f"{label}:", file=sys.stderr)
                for c in candidates:
                    print(
                        f"  - {c.get('chapter_id')}: {c.get('title')} "
                        f"(pp. {c.get('start_page')}-{c.get('end_page')})",
                        file=sys.stderr,
                    )
        return 2
    except Exception as exc:
        logging.getLogger(__name__).error("Translation failed: %s", exc)
        if args.json_output:
            print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False, indent=2))
        return 1

    if (args.manifest or args.confirm_plan) and plan is not None and m_path is not None:
        with StateStore(args.db) as store:
            fin_ir = store.load_document()
        fin_fp = compute_current_fingerprint(
            source_sha256=fin_ir.source_sha256,
            source_format=fin_ir.source_format,
            glossary_path=args.glossary,
            override_glossary_path=args.override_glossary,
            glossary_hash=summary.glossary_sha256 or None,
            tone_profile=summary.tone_profile,
            blocks=fin_ir.blocks,
            layout_mode=((plan.get("slots") or {}).get("layout_mode") or {}).get("value"),
        )
        save_manifest_run(
            m_path,
            plan=plan,
            status="batch_exported" if args.adapter == "batch-export" else "in_progress",
            run_id=run_id_for_manifest,
            db_path=args.db,
            doc_id=fin_ir.doc_id,
            confirmed=True,
            fingerprint=fin_fp,
            lifecycle_state="batch_exported" if args.adapter == "batch-export" else "in_progress",
        )

    if args.json_output:
        print(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(f"Document:            {summary.doc_id}")
        print(f"Mode / Adapter:      {summary.mode} / {summary.adapter}")
        print(f"STYLE.md sha256:     {summary.style_sha256[:16]}...")
        print(f"Glossary:            v{summary.glossary_version} ({summary.glossary_sha256[:16]}...)")
        if summary.tone_profile:
            print(
                f"Tone / Register:     {summary.tone_profile.get('preset_id')} "
                f"({summary.tone_profile.get('source')}, mixed={summary.tone_profile.get('mixed_register')})"
            )
        print(f"Chapters requested:  {summary.chapters_requested}")
        print(f"Chapters reused:     {summary.chapters_reused}")
        print(f"Blocks in scope:     {summary.total_blocks_in_scope}")
        print(f"  Cache hits:        {summary.cache_hit_blocks} (deduped={summary.deduped_blocks})")
        print(
            f"  Invalidated:       {summary.invalidated_blocks} "
            f"(style={summary.style_invalidated}, glossary={summary.glossary_invalidated}, config={summary.config_invalidated})"
        )
        if summary.changed_terms:
            print(f"  Changed terms:     {summary.changed_terms}")
        print(f"  Newly translated:  {summary.newly_translated}")
        if summary.ocr_blocks_translated or summary.manual_review_blocks:
            print(
                f"  OCR / Manual rev:  ocr_translated={summary.ocr_blocks_translated}, "
                f"manual_review_blocks={summary.manual_review_blocks}"
            )
        print(f"  Skipped:           {summary.skipped_blocks}")
        print(f"  Needs review:      {summary.needs_review_blocks}")
        print(f"  Failed:            {summary.failed_blocks}")
        print(
            f"Chunks / Calls:      {summary.chunks_processed}/{summary.chunks_planned} chunks, "
            f"{summary.model_calls} model calls, {summary.retries_performed} retries, "
            f"interrupted={summary.interrupted}"
        )
        print(f"Unresolved terms:    {summary.unresolved_terms_count}")
        print(f"Translation notes:   {summary.translation_notes_count} ({summary.translation_notes_path})")
        if summary.batch_export_path:
            print(f"Batch export file:   {summary.batch_export_path}")
        if summary.chapter_statuses:
            print("Chapter statuses:")
            for cid, st in summary.chapter_statuses.items():
                reused_tag = " [REUSED]" if cid in summary.chapters_reused else ""
                print(f"  - {cid}: {st}{reused_tag}")
        if summary.warnings:
            print(f"Warnings ({len(summary.warnings)}):")
            for w in summary.warnings[:10]:
                print(f"  - {w}")

    return 0 if summary.chunks_failed == 0 and summary.failed_blocks == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
