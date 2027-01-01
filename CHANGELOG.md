# Changelog

All notable changes to `MMxlate` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Added & Changed

- **Slide-Deck Detection, Ask-Back Gate & Visual Parity QA — Stage 1 (PR #6, `c4e4e91`):**
  - Added read-only landscape slide-deck detection (`is_slide_deck` when `>= 70%` pages satisfy `w > h * 1.15`) and visual inventory metrics (`substantive_rasters`, `small_icons`, `vector_diagram_candidate_pages`, `hero_overlay_pages`) in `parsers/pdf.py`.
  - Added `--layout-mode preserve-slide|a4-reflow|images-separate` ask-back gate (`exit 2`, suggests `preserve-slide`, never locked) in `engine/intake.py`, manifest/fingerprint tracking in `engine/cache_guard.py`, and CLI wiring across `scripts/{inspect_document,translate_book,translate_document}.py` while keeping non-slide portrait docs silently on `a4-reflow`.
  - Added 5 source-aware visual parity checks in `qa/rendering.py` (`missing_source_raster_figures`, `dropped_source_icons`, `missing_source_vector_diagrams`, `image_text_page_separation`, `slide_orientation_mismatch`).
- **Slide-Aware Typst Exporter Geometry — Stage 2 (PR #7, `ccecc6c`):**
  - Updated `exporters/pdf_exporter.py` and wired `--layout-mode` through `scripts/rebuild_pdf.py` and `scripts/translate_book.py`: landscape Typst pages (`16:9` / `4:3`) with Burmese glyph-safe spacing and unclipped continuation flow (`preserve-slide`); `<= 38%` paired slide image height cap + keep-together + Slide 1 cover guard preventing orphan image pages (`a4-reflow`); inline `[ပုံ N]` markers + Visuals Appendix (`images-separate`); non-slide portrait PDFs unchanged.
- **Slide Diagrams, Inline UI Icons & Hero Scrim Compositing — Stage 3 (PR #8, `ca9571e`):**
  - Fixed `clip_groups` isolation (`Tr58`) and added diagram-vs-text-card classification, prose-tail trimming, and horizontal showcase-strip merging in `processors/images.py` (300-DPI vector crops for charts/UI mockups while preserving text cards as native Typst cards).
  - Added translucent hero+scrim alpha compositing (`_composite_raster_stack`), `12–24pt` inline UI icon extraction (`extract_page_icons`), line-aligned card/block icon attachment in `parsers/pdf.py`, inline Typst `#grid` icon rendering + right-column vector diagram pairing in `exporters/pdf_exporter.py`, and inline icon accounting in `qa/rendering.py`.
  - Deferred post-Stage 3 polish (`SLIDE-TIMELINE-DOTS`, `SLIDE-NONCARD-MULTILINE-ICONS`, `SLIDE-DIAGRAM-LABEL-PHASE2`) documented in [`docs/DEFERRED.md`](docs/DEFERRED.md).

---

## [1.4.0] - 2026-12-31

Initial GitHub Release (`v1.4.0`), consolidating the verified CLI pre-flight intent & tone gates, Stage 15/16 mathematical integrity guards, Sagar Core 4 Burmese craft profiles, and the isolated Hybrid Layout PoC.

### Added & Changed

- **Pre-Flight 6-Slot Intent Gate & HITL Dry-Run (PR #1, `32d872a`):**
  - Extended `engine/intake.py` (`build_intake_plan()`) to validate all 6 execution slots: `source_path`, `output_path` / `--output-format` (blocking silent `.typ` binary PDF writes), `pdf_mode` (`text` | `ocr` | `auto`), `scope` (`--pages` vs `--chapter` conflict & ambiguity checks), `collision` (`resume` | `skip` | `overwrite` across output destination and `workspace/progress/<doc_id>.db`), and `glossary_path`.
  - Updated `engine/glossary.py` (`GlossaryManager.load`) to raise `FileNotFoundError` when an explicit `--glossary` path does not exist and surface a warning when `fiction_narrative` is detected without `config/glossary_fiction.json`.
  - Added `--dry-run` and `.mmxlate/manifest.json` (`schema_version: 1.0`, `plan_hash`) persistence requiring explicit `--confirm-plan <hash>` in `scripts/translate_book.py`.
  - Enforced atomic delivery collision checks and source-overwrite protection consistently in `exporters/pdf_exporter.py` and `exporters/epub_exporter.py`.
  - Set Android/Termux default output directory in `engine/intake.py` (`get_default_output_dir()`) to `/storage/emulated/0/Download/MMxlate translated documents` (overridable via `--output` or `MMXLATE_OUTPUT_DIR`).
  - Hardened multi-OS GitHub Actions CI (`.github/workflows/ci.yml`) across Ubuntu (Python 3.10–3.12), macOS (3.12), and Windows (3.12) with Typst CLI, Noto Myanmar fonts, `qpdf`, Poppler QA tools, and UTF-8 stdout handling.

- **Read-Only `--intake`, Tone Ask-Back Gate & Docs Sync (PR #2, `72129b0`):**
  - Made pure `--intake` (without `--dry-run`) strictly read-only so it never writes `.mmxlate/manifest.json`, while `--dry-run --intake` continues persisting `.mmxlate/manifest.json`.
  - Added `tone_confirmation` gating (`slots_ready=False`, exit `2`) until confirmed or overridden: detected/default tones (including `academic_paper`) are treated as suggestions only and are **never locked**; user custom `--tone` always wins.
  - Updated `.agents/skills/document-translator/SKILL.md`, `AGENTS.md`, `WORKFLOW.md`, `README.md`, `CLAUDE.md`, `GEMINI.md`, `docs/USER_GUIDE.md`, and `docs/HANDOFF.md` to require pre-flight ask-back + `--dry-run` + `--confirm-plan <hash>`, forbid ad-hoc direct in-chat book translation, and document the sanctioned `batch-export` -> chunk translation -> `batch-import` workflow.

- **Stage 15 (`C5a`) — Inline Signed-Exponent Script Integrity (`CLOSED`, `1cb62fa`):**
  - Added `processors/signed_exponent_guard.py` and integrated it into `processors/mathematics.py` and `parsers/pdf.py` (`91/91` closure tests passing; `56`-page / `12`-PDF benchmark clean; fail-closed `OD-4` Option B 300-DPI fallback).

- **Stage 16 (`C1`) — Publisher-Italic Variable+Script Inline Integrity (`CLOSED`, `1cb62fa`):**
  - Added `processors/publisher_italic_guard.py` and integrated it into `processors/mathematics.py` (`94/94` prod + `25/25` PoC tests passing; `72`-page / `16`-PDF benchmark clean; dual-script and display-fraction protection).

- **Sagar Skills Adaptation — Core 4 (`IMPLEMENTED`, `350e312`):**
  - Added `config/style_profiles/` (`burmese_craft_core.md`, `academic_paper.md`, `nonfiction.md`, `craft_career.md`, `manifest.json`, `ATTRIBUTION.md`), `engine/style_profiles.py`, and `engine/context_manager.py` integration (`360 <= 400` core tokens, `162–182 <= 200` tone overlay tokens, Western STEM digits `OD-S2`, attribution to Saturngod's `SKILL.md` definitions with zero Sagar app code copied).

- **Hybrid Layout Preservation + Reflow PoC (`ACCEPTED — PoC ONLY`, `131cd7e`):**
  - Added isolated PoC package under `processors/hybrid_layout_poc/` and `tests/hybrid_layout_poc/` (`hybrid_layout_ir_v1.0`, `22/22` tests passing). **Production integration is NOT authorized yet.**

### Known Limitations & Deferred Items

See [`docs/DEFERRED.md`](docs/DEFERRED.md) for full details and reopen conditions:
- **Hybrid Layout PoC (`HYBRID-PROD`, `HYBRID-H1`, `HYBRID-H2`, `HYBRID-H3`):** Remains isolated under `processors/hybrid_layout_poc/`; production integration into `parsers/pdf.py` and `exporters/pdf_exporter.py` is **not authorized**.
- **Stage 15 (`C5a`) Deferred Parameters:** `OD-1` / `UI-07` (`G_BS_MAX`, `G_SE_MAX`, `G_DD_MIN`, `G_DD_MAX`, `FB-LARGE`), `OD-4` Option A native signed-exponent Typst AST emission (runtime uses fail-closed Option B 300-DPI fallback), `UI-02` (`B2` symbolic bases), `UI-03` (`U+002B` raised plus), `UI-06`, and `UI-10`.
- **Stage 16 (`C1`) Deferred Tier:** `S16-EMBEDDED` (multi-term embedded dual-script / display-fraction spans fail closed).
- **Sagar Skills & OCR Deferred Items:** `OD-S1-SECONDARY` (`fiction`, `biography` overlays deferred), `OD-S4-SKIP-7` (`7` non-core Sagar skills excluded from MMxlate and archived externally for SkimLingo Cloud), and `OCR-GEMINI-FALLBACK` (not implemented).

---

## [1.3.0] - 2026-12-27

- **Initial Open-Source Repository Commit (`4897ff3`):** Core English-to-Burmese (Myanmar Unicode) translation pipeline for PDF, EPUB, and DOCX with SQLite WAL resumable state (`engine/ir.py`), `MathIR` formula protection (`processors/math_ir.py`), Typst PDF & EPUB exporters, and 4-module QA validation (`scripts/validate_output.py`).
