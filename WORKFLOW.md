# Agy Document Translator — Operational Runbook (`WORKFLOW.md`)

This runbook defines the complete **v1.0 (Phases 1–5)** operational workflow for translating English **digital PDF (single- and multi-column)**, **scanned/mixed PDF (via local Tesseract OCR)**, **EPUB 2/3**, and **DOCX** documents—in both **Chapter Mode** and **Full-Book Mode**—into publication-grade Unicode Burmese PDFs on Termux/Android with Agy.

---

## 1. Pre-Flight Checklist

1. Confirm [`STYLE.md`](STYLE.md) is present and unmodified. Every translation run hashes `STYLE.md` (`style_sha256`), enforces its rules in prompts, and invalidates stale cached translations if `STYLE.md` changes.
2. Confirm `workspace/progress/`, `workspace/temp/`, and `workspace/reports/` are writable.
3. For scanned or mixed PDFs, verify local Tesseract (`tesseract --version` and `tesseract --list-langs` includes `eng`).
4. Optional global plugin check: `agy plugin list` should show `agy-document-translator (enabled, 1.0.0)` so natural-language translation works from any directory.
5. Never write output files over the original source document. On Android/Termux, the default output directory is `"/storage/emulated/0/Download/MMxlate translated documents"` (e.g., `"/storage/emulated/0/Download/MMxlate translated documents/<stem>_mm.pdf"`).
6. **Mandatory Pre-Flight Intake, Tone & Slide Layout Confirmation, Cache Fingerprint Guard & HITL Dry-Run Gate:** Pure `--intake` (without `--dry-run`) is strictly read-only and does NOT write `.mmxlate/manifest.json`. Always run `--dry-run` (or `--dry-run --intake`) before extraction or translation to validate all slots (`source_path`, `output_path` + `--output-format pdf|epub|typst`, `--pdf-mode text|ocr|auto`, `--scope`, `--collision resume|skip|overwrite`, `--cache-action continue|archive-and-fresh|reset`, `--layout-mode preserve-slide|a4-reflow|images-separate`, `--glossary`, and `--tone`) and persist `.mmxlate/manifest.json` (`plan_hash`, `schema_version: 1.0`). Detected/default tone (including `academic_paper`) and detected slide-deck `--layout-mode` (`preserve-slide`) are **suggestions only, never locked**—ask back concisely with options before `--confirm-plan <hash>`. When an existing progress DB exists, MMxlate compares `(source_sha256, extractor_version, glossary_hash, tone_profile, block_map_hash, layout_mode)` and blocks silent `--collision resume` on any mismatch; ask the user back before reusing a post-export/QA DB or after extractor changes to choose `continue` (exact match only), `archive-and-fresh` (archives DB into `.mmxlate/archive/`), or `reset`. **Never** silently fall back to `full-book` on multi-chapter documents and **never** perform ad-hoc direct in-chat book translation (always use the CLI pipeline or the sanctioned `batch-export` -> chunk translation -> `batch-import` workflow).

---

## 1A. Pre-Flight Slot Check, Tone Gate & HITL Dry-Run (`--intake` / `--dry-run` / `--confirm-plan`)

Every `scripts/translate_book.py` run (and `--intake` / `--dry-run` checks in `scripts/inspect_document.py` and `scripts/translate_document.py`) validates required slots before touching SQLite or invoking any model:
1. **`source_path`**: Validates `.pdf`, `.epub`, or `.docx` readability; invokes `discover_documents()` disambiguation when missing or pointing to a directory.
2. **`output_path` + `--output-format`**: Supports `pdf`, `epub`, and `typst` (`.typ`), refuses extension/format mismatches (e.g., `.typ` with `--output-format pdf`) and source-overwrite destinations. Default Android output dir: `/storage/emulated/0/Download/MMxlate translated documents`.
3. **`--pdf-mode` (`text` | `ocr` | `auto`)**: Maps cleanly to parser `--ocr` (`off` | `force` | `auto`), surfaces warnings against `InspectionReport.ocr_dependent_pages`, and rejects conflicting `--pdf-mode` + `--ocr` flags.
4. **`--scope` / `--chapter` / `--pages`**: Supports `all`, single chapter selectors, comma lists, or numeric ranges (`1-3`); rejects `--pages` vs `--chapter` conflicts and blocks multi-chapter documents without explicit scope (no silent `full-book` fallback).
5. **`--collision` (`resume` | `skip` | `overwrite`) & `--cache-action` (`continue` | `archive-and-fresh` | `reset`)**: Checks both destination output and `workspace/progress/<doc_id>.db`; enforces `skip` cleanly before `os.replace`. On `--collision resume`, compares the 5-part fingerprint (`source_sha256`, `extractor_version`, `glossary_hash`, `tone_profile`, `block_map_hash`) against read-only SQLite + `.mmxlate/manifest.json` (`db_fingerprints`) metadata, blocks silent resume on any mismatch (exit `2`), restricts `--cache-action continue` to exact matches only, and supports `--cache-action archive-and-fresh` (moving superseded/post-export/QA DBs to `.mmxlate/archive/`) or `--cache-action reset`. Always ask the user back before reusing an existing progress DB after export/QA or extractor changes.
6. **`--glossary`**: Raises `FileNotFoundError` when an explicit glossary path is missing and warns/suggests `config/glossary_fiction.json` when `detect_document_type()` reports `fiction_narrative`.
7. **`--tone` (`tone_confirmation`)**: Auto-detected/default tone (including `academic_paper`) is only a suggestion (`slots_ready=False`, exit `2`) until confirmed (`--tone <preset>`) or overridden with custom tone text (e.g., `--tone "light self-study Burmese"`).
8. **`--layout-mode` (`preserve-slide` | `a4-reflow` | `images-separate`)**: When `inspect()` detects a landscape slide deck (`>= 70%` pages with `w > h * 1.15`, `is_slide_deck=True`), gates with `slots_ready=False`, exit `2` (`layout_mode_confirmation_required`, `preserve-slide` suggested only, never locked). Non-slide portrait documents auto-resolve to `a4-reflow` with no prompt. Included in `plan_hash` and `.mmxlate/manifest.json` fingerprint.

Distinct gate exit codes:
- `0`: Completed (or skipped cleanly under `--collision skip`).
- `2`: Missing, invalid, conflicting, or unconfirmed slots/tone (`EXIT_SLOTS_INCOMPLETE`).
- `4`: Dry-run / all slots + tone ready, awaiting HITL confirmation (`EXIT_AWAITING_CONFIRMATION`).
- `5`: `--confirm-plan <hash>` does not match current `.mmxlate/manifest.json` plan hash (`EXIT_PLAN_HASH_MISMATCH`).

---

## 2. Discovering Source Files on Android Shared Storage

```bash
python3 scripts/inspect_document.py --discover
python3 scripts/inspect_document.py --discover "manual" --format docx --json
python3 scripts/inspect_document.py --discover --format epub
```

Scans `/storage/emulated/0/Download`, `/storage/emulated/0/Documents`, and `~/storage/{downloads,documents,shared/...}` for `.pdf`, `.epub`, and `.docx` files safely without following symlink loops.

---

## 3. Inspecting Structure, OCR Needs & Chapter Detection

```bash
python3 scripts/inspect_document.py --input "/path/to/document.{pdf,epub,docx}"
```

Format-specific inspection:
- **PDF:** Classifies every page (`digital` | `scanned` | `mixed` | `blank`), records per-page orientation/aspect ratio and `slide_detection` (`is_slide_deck` when >=70% landscape `w > h * 1.15`, plus `visual_inventory` of substantive rasters, small icons, and vector diagrams), reports `ocr_dependent_pages` with explicit per-page `ocr_reason` (`full_page_raster_image`, `no_text_layer`, `sparse_or_garbled_text_layer`), detects chapters via PDF outline/bookmarks (`toc`, `0.95`) with mid-page heading alignment, or fallback `heading_pattern` / `font_hierarchy` / `fallback_single`.
- **EPUB:** Reads NCX/NAV TOC and spine order (`toc` `0.95` / `heading_pattern` `0.80` / `epub_spine` `0.70`), metadata, image count, HTML tables, and MathML equation count.
- **DOCX:** Traverses OOXML body in true document order, detects chapters from `Heading 1` styles (`docx_heading` / `heading_pattern` / `fallback_single`), tags `Title`/`Subtitle` front matter as cover banner metadata (never duplicated in TOC), extracts images, merged tables (`gridSpan`/`vMerge`), hyperlinks, footnotes, embedded OLE warnings, and OMML equations.

---

## 4. Multi-Column Technical PDFs & Scanned/Mixed OCR Pipeline

### Multi-Column Digital PDFs & Inline TeX/Math Preservation
- **Band-aware reading order:** Detects full-width spanning elements (paper titles, authors/affiliations, abstracts, spanning figures/tables/headings >= ~60% of printable page width or crossing the vertical gutter) that divide a page into horizontal bands. Within each band, detects genuine two-column layouts by locating the cleanest vertical gutter and reads the Left column completely top-to-bottom BEFORE the Right column top-to-bottom (never interleaving columns).
- **Column-aware captions & margin hygiene:** Links figure captions strictly within the matching column bucket (`left` / `right` / `full`) so a left-column caption never attaches to a right-column figure; excludes rotated outer side-margin stamps (e.g., vertical arXiv watermarks) from body prose.
- **TeX/Computer Modern inline & display math:** Detaches glued equation denominators/rows, reassembles prose paragraphs split by tall inline math, decodes TeX math fonts (`CMEX`, `CMSY`, `CMMI`, `CMBX` bold vectors vs italic scalars, TeX accents, sub/superscripts) into protected `[[IMATH_NNN]]` Typst math tokens, and preserves 2D inline fractions/summations as baseline-aligned 300 DPI `#box(image(...))` crops while keeping display equations/Jacobians/math tables as 300 DPI `image_fallback` crops.

### Scanned & Mixed PDF OCR (`--ocr auto|force|off`)
Available in both `scripts/extract_content.py` and `scripts/translate_book.py`:
- `--ocr auto` *(default)*: Runs local Tesseract OCR only on `ocr_dependent_pages` while keeping digital pages on the native PyMuPDF path (mixed PDFs preserve exact page-by-page reading order and discover chapter headings across digital + OCR pages).
- `--ocr force`: Runs OCR across all selected PDF pages.
- `--ocr off`: Skips OCR on scanned/mixed pages and records them honestly in `metadata.ocr_summary.ocr_pages_unprocessed` (never emits fake prose; QA blocks `full_completion: true`).
- `--ocr-lang eng`, `--ocr-dpi 300`, `--ocr-min-conf 70.0`: Configurable language, DPI, and manual-review confidence threshold.
- **Preservation guarantees:** Scanned diagrams/figures and 2D display equations (including tall integrals/fractions missed by raw OCR text) are preserved as 300 DPI PNG crops (`image_fallback`), with low-confidence/faded blocks and equation crops surfaced in `manual_review_items`.

---

## 5. Natural-Language Chapter Selection & Ambiguity Handling

Pass any selector to `--chapter`:
- Exact chapter ID: `--chapter ch_002`
- 1-based chapter number: `--chapter 2` or `--chapter "Chapter 2"`
- Chapter title / substring: `--chapter "Optimization"`

If the selector is **ambiguous** or **not found**, all CLIs exit with code `2` and print the structured `candidates` or `available` chapter list. Never guess silently—confirm with the user first.

---

## 6. Chapter Mode & Full-Book Mode Workflows

### Chapter Mode (Standalone Burmese Chapter PDF)
```bash
# 1. Dry-run gate (after confirming tone/scope; omit --dry-run when using pure read-only --intake)
python3 scripts/translate_book.py \
  --input "/path/to/book.{pdf,epub,docx}" \
  --mode chapter \
  --chapter 2 \
  --tone default \
  --output "/storage/emulated/0/Download/MMxlate translated documents/book_ch002_mm.pdf" \
  --collision resume \
  --adapter agy \
  --dry-run --json

# 2. Execute with HITL-confirmed plan_hash
python3 scripts/translate_book.py \
  --input "/path/to/book.{pdf,epub,docx}" \
  --mode chapter \
  --chapter 2 \
  --tone default \
  --output "/storage/emulated/0/Download/MMxlate translated documents/book_ch002_mm.pdf" \
  --collision resume \
  --adapter agy \
  --confirm-plan <plan_hash> \
  --json
```
Produces a standalone Burmese PDF with chapter title banner, source-book provenance subtitle, figures, equations (PDF/OCR crops or Typst MathML/OMML), merged tables, native numbered lists, and marks `ch_002` verified (`validation_status="passed"`) in SQLite upon QA pass.

### Full-Book Mode (Sequential + Verified Cache Reuse)
```bash
# 1. Dry-run gate
python3 scripts/translate_book.py \
  --input "/path/to/book.{pdf,epub,docx}" \
  --mode full-book \
  --emit-chapters \
  --tone "light self-study Burmese" \
  --pdf-mode auto \
  --collision resume \
  --output "/storage/emulated/0/Download/MMxlate translated documents/book_mm.pdf" \
  --adapter agy \
  --dry-run --json

# 2. Execute with HITL-confirmed plan_hash
python3 scripts/translate_book.py \
  --input "/path/to/book.{pdf,epub,docx}" \
  --mode full-book \
  --emit-chapters \
  --tone "light self-study Burmese" \
  --pdf-mode auto \
  --collision resume \
  --output "/storage/emulated/0/Download/MMxlate translated documents/book_mm.pdf" \
  --adapter agy \
  --confirm-plan <plan_hash> \
  --json
```
Key guarantees:
- **Sequential execution:** Chapters run one-by-one (Android Termux safe).
- **Verified chapter reuse:** Previously verified chapters with matching `(source_sha256, style_sha256, glossary_sha256, config_hash)` are reused automatically with `0` model calls (`chapters_reused`, `cache_hit_blocks`).
- **Streaming Typst assembly:** Writes per-chapter `.typ` partials (`chapters/ch_XXX.typ`) compiled via `#include` into ONE unified Burmese book PDF with rebuilt Burmese TOC (`မာတိကာ`), native PDF bookmarks, clean cover-only `ch_000` banner deduplication, and optional `--emit-chapters` intermediates.
- **No silent omission:** Refuses to build an incomplete book unless `--allow-partial` is explicitly passed.

---

## 7. Interruption, Resume, Retry & Selective Cache Invalidation

- **Safe Resume:** Every completed chunk commits atomically inside SQLite `BEGIN IMMEDIATE`. Re-run after `--max-chunks N` or interruption to resume with `0` repeated translations.
- **Retry Failed (`--retry-failed`):** Retries only `failed` / `needs_review` blocks, tracking `retry_count` and `last_error`.
- **Selective Invalidation:**
  1. **Glossary diff:** Invalidates only blocks containing changed `source_term`s (`glossary_snapshots`).
  2. **`STYLE.md` change:** Invalidates affected blocks cleanly under the new `style_sha256`.
  3. **Source document change (`source_sha256`):** Preserves translations for unchanged blocks and invalidates only modified/new blocks (`invalidated_reason="source_changed"`).

---

## 8. 4-Module Automated QA Gate (`scripts/validate_output.py`)

Every translated PDF passes through all 4 QA modules (persisted to SQLite `qa_reports`, emitting JSON + Markdown reports):
1. **Completeness & Encoding (`qa/completeness.py`):** Block/chapter completion, unprocessed OCR page guard (`ocr_pages_unprocessed`), OCR confidence & `manual_review_items`, zero Zawgyi contamination, zero leaked `[[IMATH_NNN]]` tokens, chapter boundary alignment.
2. **Terminology & Language Drift (`qa/terminology.py`):** Approved `config/glossary.json` (+ optional `--override-glossary`) enforcement, cross-chapter consistency warnings, unintended foreign-script drift detection, and `unresolved_terms` surfacing.
3. **Technical & Structural Integrity (`qa/structure.py`):** Numeric parity (normalizing Myanmar digits `၀–၉` to `0–9`), equation/math symbol & asset integrity, scientific unit & citation parity, rectangular/span-valid tables, `Figure`/`Table`/`Eq.` reference parity, and heading hierarchy checks.
4. **PDF Rendering & Visual Verification (`qa/rendering.py`):** `qpdf --check`, `pdfinfo`, `pdffonts`, embedded Myanmar fonts, TOC/bookmark parity, image parity, empty-page & `.notdef`/`U+FFFD` checks, automated PyMuPDF bbox clipping/overflow inspection (`clipped_elements`, `overflow_pages`), source SHA-256 immutability, and rasterized PNG previews in `workspace/reports/`.

Always inspect sample rasterized PNGs and report any `manual_review_items` or `unresolved_issues` before claiming final completion.
