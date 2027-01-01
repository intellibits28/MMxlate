#!/usr/bin/env python3
"""Rebuild a translated Burmese PDF (Chapter Mode or Full-Book Mode) from SQLite StateStore."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.ir import StateStore
from engine.notes import load_note_overrides
from exporters.pdf_exporter import IncompleteTranslationError, TypstPDFExporter


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compile translated DocumentIR from SQLite into a Myanmar Unicode PDF via Typst."
    )
    parser.add_argument("--db", required=True, type=str, help="Path to SQLite progress database")
    parser.add_argument("--output", "-o", required=True, type=str, help="Destination PDF path (never overwrites source)")
    parser.add_argument(
        "--mode",
        choices=("chapter", "full-book"),
        default=None,
        help="Build mode (defaults to 'chapter' when --chapter is passed, else 'full-book')",
    )
    parser.add_argument(
        "--chapter",
        type=str,
        default=None,
        help="Chapter selector (ID like ch_002, 1-based number like 2, or chapter title/name)",
    )
    parser.add_argument(
        "--emit-chapters",
        action="store_true",
        help="In full-book mode, also compile standalone per-chapter PDFs under workspace/temp/<doc_id>/chapters/",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow rebuilding even when translatable blocks remain pending or failed (explicit opt-in)",
    )
    parser.add_argument(
        "--keep-typ",
        action="store_true",
        help="Keep generated Typst (.typ) source files in workspace/temp/<doc_id>/",
    )
    parser.add_argument(
        "--workspace",
        type=str,
        default=str(REPO_ROOT / "workspace"),
        help="Workspace directory (default: <repo>/workspace)",
    )
    parser.add_argument(
        "--notes-mode",
        choices=("none", "appendix", "chapter-end"),
        default="appendix",
        help="How to render non-dismissed Burmese Translation Notes in output PDF (default: appendix).",
    )
    parser.add_argument(
        "--notes-overrides",
        type=str,
        default=None,
        help="Optional JSON file overriding/dismissing/confirming Translation Notes before rendering.",
    )
    parser.add_argument(
        "--first-line-indent",
        type=str,
        default="1.8em",
        help="Paragraph first-line tab indent for Typst prose (e.g. 1.8em, 0pt; default: 1.8em).",
    )
    parser.add_argument(
        "--layout-mode",
        choices=("preserve-slide", "a4-reflow", "images-separate"),
        default=None,
        help="Layout mode for slide/PDF export: preserve-slide, a4-reflow (default), or images-separate.",
    )
    parser.add_argument("--json", action="store_true", help="Output rebuild summary as JSON")
    args = parser.parse_args(argv)

    mode = args.mode or ("chapter" if args.chapter else "full-book")
    if mode == "chapter" and not args.chapter:
        parser.error("--mode chapter requires --chapter <selector>")

    db_path = Path(args.db).expanduser().resolve()
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite progress database not found: {db_path}")

    with StateStore(db_path) as store:
        ir = store.load_document()

        resolved_chapter_id: str | None = None
        if mode == "chapter":
            res = store.resolve_chapter_selector(args.chapter)
            if res["status"] != "matched":
                err_payload = {
                    "error": "chapter_resolution_failed",
                    "selector": args.chapter,
                    "resolution": res,
                }
                if args.json:
                    print(json.dumps(err_payload, indent=2, ensure_ascii=False))
                else:
                    print(f"ERROR: Could not resolve chapter selector {args.chapter!r} ({res['status']}).", file=sys.stderr)
                    if res.get("reason"):
                        print(f"Reason: {res['reason']}", file=sys.stderr)
                    items = res.get("candidates") or res.get("available") or []
                    if items:
                        print("Chapters:", file=sys.stderr)
                        for item in items:
                            print(
                                f"  - {item.get('chapter_id')}: {item.get('title')} "
                                f"(pp. {item.get('start_page')}-{item.get('end_page')})",
                                file=sys.stderr,
                            )
                return 2
            resolved_chapter_id = res["chapter"].chapter_id

        if args.notes_overrides:
            for ov in load_note_overrides(args.notes_overrides):
                store.apply_translation_note_override(
                    ov["note_id"],
                    status=ov.get("status"),
                    confirmed=ov.get("confirmed"),
                    note_burmese=ov.get("note_burmese"),
                )
        active_notes = (
            store.get_translation_notes(chapter_id=resolved_chapter_id, include_dismissed=False)
            if args.notes_mode != "none"
            else []
        )

        exporter = TypstPDFExporter(first_line_indent=args.first_line_indent)
        try:
            result = exporter.export_pdf(
                ir=ir,
                output_path=args.output,
                workspace_dir=args.workspace,
                chapter_id=resolved_chapter_id,
                keep_typ=args.keep_typ,
                allow_partial=args.allow_partial,
                emit_chapters=(args.emit_chapters and mode == "full-book"),
                translation_notes=active_notes,
                notes_mode=args.notes_mode,
                layout_mode=args.layout_mode,
            )
        except IncompleteTranslationError as exc:
            err_payload = {
                "error": "incomplete_translation",
                "message": str(exc),
                "incomplete": exc.incomplete_summary,
            }
            if args.json:
                print(json.dumps(err_payload, indent=2, ensure_ascii=False))
            else:
                print(f"ERROR: {exc}", file=sys.stderr)
            return 3

        scope = resolved_chapter_id if resolved_chapter_id else "full_document"
        store.record_output(scope=scope, output_path=str(result.output_pdf_path), sha256=result.sha256)
        for ch_pdf in result.chapter_pdfs:
            store.record_output(
                scope=ch_pdf["chapter_id"],
                output_path=str(ch_pdf["pdf_path"]),
                sha256=ch_pdf["sha256"],
            )

    summary = {
        "doc_id": ir.doc_id,
        "mode": mode,
        "scope": scope,
        "layout_mode": result.layout_mode,
        "output_pdf": str(result.output_pdf_path),
        "sha256": result.sha256,
        "blocks_rendered": result.blocks_rendered,
        "images_embedded": result.images_embedded,
        "equation_images_embedded": result.equation_images_embedded,
        "untranslated_warnings": result.untranslated_warnings,
        "notes_mode": args.notes_mode,
        "translation_notes_rendered": result.translation_notes_rendered,
        "chapter_pdfs": result.chapter_pdfs,
        "typ_path": str(result.typ_path) if args.keep_typ else None,
    }

    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print("=" * 68)
        print(f"PDF Rebuild Complete ({mode}: {scope})")
        print("=" * 68)
        print(f"Document ID:       {ir.doc_id}")
        print(f"Layout mode:       {result.layout_mode}")
        print(f"Output PDF:        {result.output_pdf_path}")
        print(f"SHA-256:           {result.sha256}")
        print(f"Blocks rendered:   {result.blocks_rendered}")
        print(f"Images embedded:   {result.images_embedded}")
        print(f"Eq crops embedded: {result.equation_images_embedded}")
        print(f"Notes mode:        {args.notes_mode} ({result.translation_notes_rendered} note(s) rendered)")
        if result.chapter_pdfs:
            print(f"Chapter PDFs:      {len(result.chapter_pdfs)} emitted")
            for cp in result.chapter_pdfs:
                print(f"  - {cp['chapter_id']}: {cp['pdf_path']}")
        if result.untranslated_warnings:
            print(
                f"WARNING:           {result.untranslated_warnings} translatable block(s) had no translation and fell back to source text."
            )
        if args.keep_typ:
            print(f"Typst source:      {result.typ_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
