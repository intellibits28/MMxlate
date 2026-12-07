#!/usr/bin/env python3
"""Rebuild a translated Burmese EPUB 3 (Chapter Mode or Full-Book Mode) from SQLite StateStore."""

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
from exporters.epub_exporter import EPUBExporter
from exporters.pdf_exporter import IncompleteTranslationError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Package translated DocumentIR from SQLite into a Myanmar Unicode EPUB 3 archive."
    )
    parser.add_argument("--db", required=True, type=str, help="Path to SQLite progress database")
    parser.add_argument("--output", "-o", required=True, type=str, help="Destination .epub path (never overwrites source)")
    parser.add_argument(
        "--mode",
        choices=("chapter", "full-book"),
        default=None,
        help="Build mode (defaults to 'chapter' when --chapter is passed, else 'full-book')",
    )
    parser.add_argument("--chapter", type=str, default=None, help="Chapter selector (ID, 1-based number, or title)")
    parser.add_argument("--allow-partial", action="store_true", help="Allow rebuilding even when unfinished blocks remain")
    parser.add_argument("--workspace", type=str, default=str(REPO_ROOT / "workspace"), help="Workspace directory")
    parser.add_argument(
        "--notes-mode",
        choices=("none", "appendix", "chapter-end"),
        default="none",
        help="How to include non-dismissed Translation Notes inside EPUB (default: none).",
    )
    parser.add_argument("--notes-overrides", type=str, default=None, help="Optional JSON note overrides path")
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
                err_payload = {"error": "chapter_resolution_failed", "selector": args.chapter, "resolution": res}
                if args.json:
                    print(json.dumps(err_payload, indent=2, ensure_ascii=False))
                else:
                    print(f"ERROR: Could not resolve chapter selector {args.chapter!r} ({res['status']}).", file=sys.stderr)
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

        exporter = EPUBExporter()
        try:
            result = exporter.export_epub(
                ir=ir,
                output_path=args.output,
                workspace_dir=args.workspace,
                chapter_id=resolved_chapter_id,
                allow_partial=args.allow_partial,
                translation_notes=active_notes,
                notes_mode=args.notes_mode,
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
        store.record_output(scope=scope, output_path=str(result.output_path), sha256=result.sha256)

    summary = {
        "doc_id": ir.doc_id,
        "mode": mode,
        "scope": scope,
        "output_epub": str(result.output_path),
        "sha256": result.sha256,
        "blocks_rendered": result.blocks_rendered,
        "images_embedded": result.images_embedded,
        "chapters_written": result.chapters_written,
        "untranslated_warnings": result.untranslated_warnings,
        "notes_mode": args.notes_mode,
        "translation_notes_rendered": result.translation_notes_rendered,
    }
    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print("=" * 68)
        print(f"EPUB Rebuild Complete ({mode}: {scope})")
        print("=" * 68)
        print(f"Output EPUB:       {result.output_path}")
        print(f"SHA-256:           {result.sha256}")
        print(f"Chapters written:  {result.chapters_written}")
        print(f"Blocks rendered:   {result.blocks_rendered}")
        print(f"Images embedded:   {result.images_embedded}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
