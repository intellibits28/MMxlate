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
5. **Interactive Pre-Flight Intake & Auto Tone Selection (`--intake`, `--tone`, `--doc-type`, `--mixed-register`):**
   - Priority chain: `Explicit User Tone (--tone / --register)` > `Auto-detected Document Type` > `Default (natural, clear, accurate self-study / formal-neutral Burmese; keep established technical/math terms in English)`.
   - `--tone` accepts either a preset (`default`, `academic_paper`, `textbook_tutorial`, `technical_manual`, `legal_document`, `business_report`, `general_article`, `fiction_narrative`) or a free-text custom tone description.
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
# Chapter mode
python3 scripts/translate_book.py \
  --input "<source.{pdf,epub,docx}>" \
  --mode chapter --chapter 2 \
  --output "<dest_ch002_mm.pdf>" \
  --adapter claude --json

# Full-book mode
python3 scripts/translate_book.py \
  --input "<source.{pdf,epub,docx}>" \
  --mode full-book --emit-chapters \
  --ocr auto --ocr-lang eng --ocr-dpi 300 --ocr-min-conf 70.0 \
  --output "<dest_book_mm.pdf>" \
  --adapter openai --json
```

### Modular Step-by-Step Pipeline

1. **Check environment:** `python3 scripts/doctor.py`
2. **Inspect document:** `python3 scripts/inspect_document.py --input "<source.{pdf,epub,docx}>"`
3. **Extract IR + SQLite DB:** `python3 scripts/extract_content.py --input "<source.{pdf,epub,docx}>" [--ocr auto|force|off]`
4. **Translate chunks:** `python3 scripts/translate_document.py --db "workspace/progress/<doc_id>.db" --adapter <adapter>` (or `--adapter batch-export` / `batch-import` inside the active agent session)
5. **Rebuild output:** `python3 scripts/rebuild_pdf.py --db "workspace/progress/<doc_id>.db" --output "<dest_mm.pdf>" --mode full-book` (or `scripts/rebuild_epub.py` for EPUB)
6. **Run QA Gate & visual inspection:** `python3 scripts/validate_output.py --db "workspace/progress/<doc_id>.db" --pdf "<dest_mm.pdf>" --glossary config/glossary.json`
