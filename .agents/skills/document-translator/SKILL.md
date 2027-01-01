---
name: document-translator
description: Translate English digital (single- and multi-column), scanned, and mixed PDF, EPUB, and DOCX documents, books, chapters, technical manuals, and research papers into natural Unicode Burmese PDFs or EPUBs with local Tesseract OCR for scanned pages while preserving document structure, figures, borderless/merged tables, lists, hyperlinks, footnotes, and native 2D Typst math under STYLE.md, resumable SQLite caching, and 4-module automated QA checks.
---

# MMxlate Document Translator (`document-translator`) — v1.3

Use this skill whenever the user asks to translate a digital (single- or multi-column), scanned, or mixed PDF, EPUB, or DOCX book, a specific chapter (e.g., *"translate chapter 2"*, *"translate the Optimization chapter"*), a technical manual, or a research paper into Burmese (Myanmar Unicode), inspect a document before translating, resume an interrupted translation, or rebuild and validate a translated PDF/EPUB.

> Works with **any CLI agent** (Claude Code, Codex CLI, Gemini CLI, Antigravity/`agy`, OpenCode, etc.) and standalone Python CLI. Start by checking environment readiness with `python3 scripts/doctor.py`.

## Core Rules (Non-Negotiable)

1. **Always enforce [`STYLE.md`](../../../STYLE.md) and [`config/glossary.json`](../../../config/glossary.json) before translating.** Never modify `STYLE.md`.
2. **Never overwrite the source file.** Always write translated outputs to a separate path (e.g., `<stem>_mm.pdf` or `<stem>_ch002_mm.pdf`) via FUSE-safe atomic delivery.
3. **Unicode Burmese only & prose completeness.** Never emit Zawgyi encoding or garbled Myanmar combining clusters; translate every English prose sentence completely (never leave embedded English prose paragraphs untranslated inside translated sections).
4. **Strict non-mutation & Structured Translation Notes (`--notes-mode appendix|chapter-end|none`):**
   - **Never** silently alter, "fix", or guess suspected errors in `source_text` or equations (`trg_blocks_immutable_source_text` enforces this in SQLite). Always translate literally (or preserve source/math) and record a structured Translation Note instead.
   - MVP note categories (`schemas/translation_notes.json`): `extraction_uncertainty`, `possible_source_error`, and `terminology_ambiguity`. Unconfirmed model notes carry `[မူရင်းသံသယ — စစ်ဆေးရန်]`.
5. **Mandatory Pre-Flight Intent, Tone Confirmation & HITL Dry-Run Gate (`--intake`, `--dry-run`, `--confirm-plan <hash>`, `.mmxlate/manifest.json`):**
   - **Pure `--intake` (without `--dry-run`) is strictly read-only** (never writes `.mmxlate/manifest.json`). Running `--dry-run` (or `--dry-run --intake`) persists `.mmxlate/manifest.json` (`schema_version: 1.0`).
   - Validate all slots before extracting, mutating SQLite, or translating: `source_path` (`.pdf`/`.epub`/`.docx` + `discover_documents()` disambiguation), `output_path` + aligned `--output-format` (`pdf` | `epub` | `typst`, never writing binary PDF bytes to `.typ`; Android default output dir: `/storage/emulated/0/Download/MMxlate translated documents`), `--pdf-mode` (`text` | `ocr` | `auto` -> parser `off` | `force` | `auto`), `--scope` (`all`, chapter selector/list/range, conflict checks with `--pages`), `--collision` (`resume` | `skip` | `overwrite` across both output destination and `workspace/progress/<doc_id>.db`) + `--cache-action` (`continue` on exact fingerprint match only | `archive-and-fresh` | `reset`), `--layout-mode` (`preserve-slide` | `a4-reflow` | `images-separate`), `--glossary` (fails with `FileNotFoundError` if missing; suggests `config/glossary_fiction.json` for `fiction_narrative`), and **`tone`** (`tone_confirmation`).
   - **Slide-Deck Orientation & Visual Inventory Ask-Back (`--layout-mode`):** When >=70% of PDF pages are landscape (`w > h * 1.15`), `inspect()` sets `is_slide_deck=True` and reports `visual_inventory` counts (substantive rasters, small UI icons, vector diagram pages). Unless `--layout-mode` is passed, intake gates with `slots_ready=False` (exit `2`, `layout_mode_confirmation_required`, `preserve-slide` suggested only, never locked). Non-slide portrait docs default silently to `a4-reflow`. Rendering QA (`qa/rendering.py`) checks source-vs-output visual parity (`missing_source_raster_figures` error, `dropped_source_icons` / `missing_source_vector_diagrams` / `image_text_page_separation` warnings, `slide_orientation_mismatch` info).
   - **Cache Fingerprint Guard & Archive-First Lifecycle (`.mmxlate/archive/`):** Every intake/resume compares the 5-part fingerprint (`source_sha256`, `extractor_version`, `glossary_hash`, `tone_profile`, `block_map_hash`) read-only against existing SQLite/sidecar state (`db_fingerprints` in `.mmxlate/manifest.json`). Silent `--collision resume` is blocked (exit `2`) whenever any fingerprint mismatches (and `--cache-action continue` is only allowed on exact match). Whenever an existing progress DB reflects a completed export/QA run (`post_export_or_qa`) or an extractor/glossary/tone/source change, agents **MUST ask the user back** to choose `continue` (exact match only), `archive-and-fresh` (moves existing DB + metadata snapshot into `.mmxlate/archive/` before starting fresh), or `reset`.
   - **Tone is always a suggestion, never a lock:** Auto-detected/default tone (including `academic_paper`) is only a suggestion and gates as `slots_ready=False` (exit `2`) until explicitly confirmed (`--tone <preset>`) or overridden with any custom `--tone "<description>"` (e.g., translating Matrix Calculus in a light self-study Burmese style). Agents must ask concise clarifying questions with options (including `tone_confirmation`) before calling `--confirm-plan <hash>`.
   - **Forbidden vs. Sanctioned In-Session Translation:** **Never** perform ad-hoc direct in-chat book/chapter translation or silently fall back to `full-book` on a multi-chapter document. Always use the CLI pipeline (`scripts/translate_book.py`) OR the **sanctioned in-session `batch-export` -> chunk translation -> `batch-import` workflow** (`scripts/translate_document.py` + `schemas/translation_chunk_response.json` + `STYLE.md`).
   - Gate exit codes: `2` = missing/invalid/ambiguous slots (including unconfirmed `tone_confirmation`, unconfirmed `layout_mode_confirmation` on slide decks, or blocked cache fingerprint mismatch), `4` = dry-run / all slots ready, awaiting HITL confirmation (`--confirm-plan <hash>`), `5` = `--confirm-plan` hash mismatch.
   - Priority chain for tone: `Explicit User Tone (--tone / --register)` > `Explicit Doc Type (--doc-type)` > `Auto-detected Document Type (suggestion only)` > `Default (natural, clear, accurate self-study / formal-neutral Burmese; keep established technical/math terms in English)`.
   - `--tone` accepts either a preset (`default`, `academic_paper`, `textbook_tutorial`, `technical_manual`, `legal_document`, `business_report`, `general_article`, `fiction_narrative`) or any free-text custom tone description.
6. **Token & Cost Guardrails (`--compact-prompt`, hash deduplication):** Pass `--compact-prompt` for long/math-heavy books (~350–450 token core prompt while still verifying full `style_sha256`), word-boundary scoped glossary matching, SQLite `source_text_sha256` deduplication, and targeted retries on failing blocks only.
7. **Preserve reading order, visual, table, list, hyperlink & mathematical integrity:**
   - **Multi-column PDFs:** Band-aware two-column sorting reads the Left column completely top-to-bottom before the Right column; clip-aware vector diagram extraction and caption-to-figure proximity respect column boundaries.
   - **Borderless & merged tables:** Whitespace-aligned borderless tables (PDF) and merged tables (`colspan`/`rowspan` in EPUB/DOCX/PDF) render as structured Typst `#table(...)` blocks.
   - **Math fidelity:** Digital PDF equations reconstruct into native selectable 2D Typst math (`$...$`) with TeX/Computer Modern decoding (`bold(x)` vectors vs italic scalars); EPUB MathML & DOCX OMML convert to native Typst math; scanned equations use neighbor-clamped 300 DPI crops (`image_fallback` + `manual_review_required`). Never guess broken or OCR-corrupted formulas.
   - **Typst single-source TOC:** Strip duplicate printed Contents body sections so `#outline` provides a single accurate `မာတိကာ` with translated pagination.
8. **Scanned & Mixed PDF OCR Honesty (`--ocr auto|force|off`):**
   - Digital text/math pages stay off Tesseract OCR (`processors/ocr_guardrail.py`); scanned/mixed pages use local Tesseract (`300 DPI`). Never silently drop scanned pages.
9. **Ambiguity safety for Chapter Mode.** When a chapter selector matches multiple chapters or none, stop and present candidate choices.
10. **Sequential execution & SQLite cache reuse.** Process chapters sequentially (RAM/rate-limit safe). Verified chapters reuse cached blocks with `0` model calls unless `source_sha256`, `style_sha256`, `glossary_sha256`, or `config_hash` changes.
11. **4-Module QA Gate — No Fake Completion.** Never claim completion until `scripts/validate_output.py` passes (`completeness`, `terminology`, `structure`, `rendering`) and rasterized output PNGs are visually inspected.

## Standard Workflows

See [`WORKFLOW.md`](../../../WORKFLOW.md) and [`docs/USER_GUIDE.md`](../../../docs/USER_GUIDE.md).

### One-Command Orchestrator (`scripts/translate_book.py`)

Supported adapters: `claude`, `codex`, `gemini`, `agy`, `cli` (`--cli-cmd`), `openai`, `batch-export`, `batch-import`.

```bash
# 0. Read-only intake preview (no .mmxlate/manifest.json write; exit 2 if slots/tone need ask-back)
python3 scripts/translate_book.py \
  --input "<source.{pdf,epub,docx}>" \
  --intake --json

# 1. Pre-flight Dry-Run Gate after user confirms options/tone (persists .mmxlate/manifest.json; exit 4 when ready)
python3 scripts/translate_book.py \
  --input "<source.{pdf,epub,docx}>" \
  --mode chapter --chapter 2 \
  --tone default \
  --output "/storage/emulated/0/Download/MMxlate translated documents/<stem>_ch002_mm.pdf" \
  --output-format pdf --pdf-mode auto --collision resume \
  --adapter claude --dry-run --json

# 2. Execute after HITL confirmation with --confirm-plan <plan_hash>
python3 scripts/translate_book.py \
  --input "<source.{pdf,epub,docx}>" \
  --mode chapter --chapter 2 \
  --tone default \
  --output "/storage/emulated/0/Download/MMxlate translated documents/<stem>_ch002_mm.pdf" \
  --output-format pdf --pdf-mode auto --collision resume \
  --adapter claude --confirm-plan <plan_hash> --json

# Full-book mode (after --dry-run + HITL --confirm-plan <plan_hash>)
python3 scripts/translate_book.py \
  --input "<source.{pdf,epub,docx}>" \
  --mode full-book --emit-chapters \
  --tone "light self-study Burmese" \
  --pdf-mode auto --ocr-lang eng --ocr-dpi 300 --ocr-min-conf 70.0 \
  --collision resume \
  --output "/storage/emulated/0/Download/MMxlate translated documents/<stem>_mm.pdf" \
  --adapter openai --confirm-plan <plan_hash> --json
```

### Modular Step-by-Step Pipeline

1. **Check environment:** `python3 scripts/doctor.py`
2. **Inspect document:** `python3 scripts/inspect_document.py --input "<source.{pdf,epub,docx}>"`
3. **Extract IR + SQLite DB:** `python3 scripts/extract_content.py --input "<source.{pdf,epub,docx}>" [--ocr auto|force|off]`
4. **Translate chunks:** `python3 scripts/translate_document.py --db "workspace/progress/<doc_id>.db" --adapter <adapter>` (or `--adapter batch-export` / `batch-import` inside the active agent session)
5. **Rebuild output:** `python3 scripts/rebuild_pdf.py --db "workspace/progress/<doc_id>.db" --output "<dest_mm.pdf>" --mode full-book` (or `scripts/rebuild_epub.py` for EPUB)
6. **Run QA Gate & visual inspection:** `python3 scripts/validate_output.py --db "workspace/progress/<doc_id>.db" --pdf "<dest_mm.pdf>" --glossary config/glossary.json`
