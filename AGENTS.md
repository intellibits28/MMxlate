# MMxlate — Agent Operating Guide

This file provides universal instructions for **any CLI coding or translation agent** (Claude Code, OpenAI Codex CLI, Gemini CLI, Antigravity/Agy, OpenCode, Cursor, Windsurf, Aider, etc.) working in `MMxlate`.

## Project Purpose

`MMxlate` is a resumable, structure-preserving English-to-Burmese (Myanmar Unicode) document translation pipeline supporting **digital PDF (single & multi-column)**, **scanned/mixed PDF (Tesseract OCR)**, **EPUB 2/3**, and **DOCX** inputs, producing publication-grade **Burmese Typst PDFs** and **reflowable EPUBs**.

> **Platform note:** MMxlate is **currently optimized and battle-tested on Android / Termux**, while cross-platform path, font, and CLI adapters support Linux, macOS, and Windows. Always start by checking dependencies with `python3 scripts/doctor.py`.

## Non-Negotiable Rules

1. **Follow [`STYLE.md`](STYLE.md) and [`config/glossary.json`](config/glossary.json).** Never modify `STYLE.md` unless explicitly requested by the user.
2. **Never overwrite source files or live progress databases arbitrarily.** Output to a separate file (e.g. `"/storage/emulated/0/Download/MMxlate translated documents/<stem>_mm.pdf"` on Android/Termux, or `$MMXLATE_OUTPUT_DIR/<stem>_mm.pdf`). When experimenting on an existing DB, copy it first.
3. **Myanmar Unicode only (zero Zawgyi).** Never emit Zawgyi encoding or orphan Myanmar combining marks.
4. **Preserve protected tokens & notation.** Keep `[[IMATH_NNN]]`, `[[MATH_NNN]]`, and `[[CODE_NNN]]` tokens intact, and respect bold vectors vs. italic scalars. Never guess broken/garbled equations — record a Translation Note instead.
5. **No fake completion.** Never claim a translation is complete until `scripts/validate_output.py` passes (`errors == 0`) AND rasterized output pages (`workspace/reports/<doc_id>_qa_pages/`) have been visually inspected.
6. **Pre-Flight Intake, Tone Ask-Back, Slide Layout Ask-Back, Cache Fingerprint Guard & HITL Dry-Run Gate.** Pure `--intake` (without `--dry-run`) is strictly read-only and never writes `.mmxlate/manifest.json`. Always run `--dry-run` (or `--dry-run --intake`) to validate all slots (`source_path`, `output_path`/`--output-format pdf|epub|typst`, `--pdf-mode text|ocr|auto`, `--scope`, `--collision resume|skip|overwrite`, `--cache-action continue|archive-and-fresh|reset`, `--layout-mode preserve-slide|a4-reflow|images-separate`, `--glossary`, and `--tone` confirmation) and persist `.mmxlate/manifest.json` (`plan_hash`, `schema_version: 1.0`), then ask concise clarifying questions with options (including `tone_confirmation` — detected/default tone such as `academic_paper` is a suggestion only, never locked; custom `--tone` always wins — and `layout_mode_confirmation` when `is_slide_deck` is detected) and wait for HITL confirmation (`--confirm-plan <hash>`) before extraction or translation. Exit codes `2`, `4`, and `5` remain authoritative.
   - **Slide-Deck Landscape Gate (`--layout-mode`):** When >=70% of PDF pages are landscape (`w > h * 1.15`), `inspect()` flags `is_slide_deck=True` with a source visual inventory (rasters, icons, vector diagrams), and intake blocks with exit `2` (`layout_mode_confirmation_required`, `preserve-slide` suggested only, never locked) until `--layout-mode preserve-slide|a4-reflow|images-separate` is chosen (non-slide docs auto-resolve `a4-reflow` silently). Rendering QA (`qa/rendering.py`) checks source-vs-output image/vector parity (`missing_source_raster_figures` error, `dropped_source_icons` / `missing_source_vector_diagrams` / `image_text_page_separation` warnings, `slide_orientation_mismatch` info).
   - **Cache Fingerprint & Archive-First Ask-Back:** MMxlate compares the fingerprint (`source_sha256`, `extractor_version`, `glossary_hash`, `tone_profile`, `block_map_hash`, plus `layout_mode` in sidecar metadata) against existing SQLite/sidecar state (`db_fingerprints`). Silent `--collision resume` is blocked (exit `2`) if any fingerprint mismatches (`--cache-action continue` is permitted only on exact match). Before reusing an existing progress DB after export/QA (`post_export_or_qa`) or extractor/glossary/tone/source changes, **always ask the user back** to choose `continue` (exact match only), `archive-and-fresh` (archives the existing DB to `.mmxlate/archive/` before starting fresh), or `reset`. **Never** silently fall back to `full-book` on multi-chapter documents, and **never** perform ad-hoc direct in-chat book translation (always use the CLI pipeline or the sanctioned `batch-export` -> chunk translation -> `batch-import` workflow).

## Standard 5-Step Pipeline (Relative Paths)

```bash
# 0. Verify environment, fonts, Typst, and CLI tools
python3 scripts/doctor.py

# 1. Read-only intake preview (no manifest write) -> ask user back for tone/scope/output, then run --dry-run gate (.mmxlate/manifest.json)
python3 scripts/inspect_document.py --input "<source_file>" --intake --json
python3 scripts/translate_book.py --input "<source_file>" --mode full-book --tone default --output "/storage/emulated/0/Download/MMxlate translated documents/<stem>_mm.pdf" --collision resume --dry-run --json

# 2. Extract DocumentIR + SQLite resumable state (or run translate_book.py --confirm-plan <plan_hash>)
python3 scripts/extract_content.py --input "<source_file>" --json

# 3. Translate (pick one backend: claude | codex | gemini | agy | openai | cli | batch-export/import)
python3 scripts/translate_document.py --db "workspace/progress/<doc_id>.db" --adapter claude --json

# 4. Rebuild PDF (Typst) or EPUB
python3 scripts/rebuild_pdf.py --db "workspace/progress/<doc_id>.db" --output "<output_mm.pdf>" --mode full-book --json
# or EPUB:
python3 scripts/rebuild_epub.py --db "workspace/progress/<doc_id>.db" --output "<output_mm.epub>" --json

# 5. Validate (completeness, terminology, structure, rendering + qpdf)
python3 scripts/validate_output.py --db "workspace/progress/<doc_id>.db" --pdf "<output_mm.pdf>" --glossary config/glossary.json --json
```

## In-Agent Batch Handoff Workflow (Zero Extra API Calls)

If **you** (the active CLI agent session) want to translate the chunks directly without spawning nested subprocesses:

1. Export structured prompts:
   ```bash
   python3 scripts/translate_document.py \
     --db "workspace/progress/<doc_id>.db" \
     --adapter batch-export \
     --batch-file "workspace/temp/<doc_id>_prompts.json"
   ```
2. Translate each chunk adhering strictly to `STYLE.md`, the glossary in the prompt, and `schemas/translation_chunk_response.json`, writing `responses.json`.
3. Import, validate, and rebuild:
   ```bash
   python3 scripts/translate_document.py \
     --db "workspace/progress/<doc_id>.db" \
     --adapter batch-import \
     --batch-file "workspace/temp/<doc_id>_responses.json"
   python3 scripts/rebuild_pdf.py --db "workspace/progress/<doc_id>.db" --output "<output_mm.pdf>" --mode full-book
   python3 scripts/validate_output.py --db "workspace/progress/<doc_id>.db" --pdf "<output_mm.pdf>" --glossary config/glossary.json
   ```

## Full Documentation

- [README.md](README.md) — capabilities, architecture, and how to extend MMxlate
- [docs/INSTALL.md](docs/INSTALL.md) — Termux/Android, Linux, macOS, and Windows setup
- [docs/USER_GUIDE.md](docs/USER_GUIDE.md) — workflows, tone presets, glossaries, OCR, QA & troubleshooting
- [WORKFLOW.md](WORKFLOW.md) — detailed CLI operational reference
- [`.agents/skills/document-translator/SKILL.md`](.agents/skills/document-translator/SKILL.md) — agent skill specification
