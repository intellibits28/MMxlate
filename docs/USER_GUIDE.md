# MMxlate User Guide

> **မြန်မာလို အကြံပြုချက်:** စာအုပ်အရှည်ကြီးများကို ဘာသာပြန်ရာတွင် အခန်း ၁ ခန်းချင်းစီ (`--mode chapter --chapter <n>`) အရင်စမ်းသပ်စစ်ဆေးပြီးမှ `--mode full-book` ဖြင့် တစ်အုပ်လုံး run ခြင်းက token ကုန်ကျစရိတ်သက်သာပြီး အရည်အသွေး ပိုသေချာစေပါသည်။

---

## 1. Three Ways to Run MMxlate

### Option A: One-Command Orchestrator (`scripts/translate_book.py`)
Runs **Pre-Flight Gate (`--dry-run` -> `--confirm-plan`) → Inspect → Extract → Translate → Rebuild → QA Validate**. On Android/Termux, the default output directory is `"/storage/emulated/0/Download/MMxlate translated documents"`.

Gate exit codes: `0` = completed/skipped (`--collision skip`), `2` = missing/invalid/ambiguous slots, unconfirmed `--tone`, or unconfirmed `--layout-mode` on landscape slide decks, `4` = `--dry-run` / awaiting HITL confirmation (`--confirm-plan <plan_hash>`), `5` = `--confirm-plan` hash mismatch.

```bash
# 0. Read-only intake preview (no .mmxlate/manifest.json write)
python3 scripts/translate_book.py --input "/path/to/book.pdf" --intake --json

# 1. Dry-run gate for Chapter mode (persists .mmxlate/manifest.json; exit 4 when ready)
python3 scripts/translate_book.py \
  --input "/path/to/book.pdf" \
  --mode chapter \
  --chapter 2 \
  --tone default \
  --collision resume \
  --adapter claude \
  --output "/storage/emulated/0/Download/MMxlate translated documents/book_ch02_mm.pdf" \
  --dry-run --json

# 2. Execute after HITL confirmation (--confirm-plan <plan_hash>, or --yes with explicit slots & --tone)
python3 scripts/translate_book.py \
  --input "/path/to/book.pdf" \
  --mode chapter \
  --chapter 2 \
  --tone default \
  --collision resume \
  --adapter claude \
  --output "/storage/emulated/0/Download/MMxlate translated documents/book_ch02_mm.pdf" \
  --confirm-plan <plan_hash> --json

# Full-book mode (with custom tone override, standalone per-chapter PDFs, and compact prompt)
python3 scripts/translate_book.py \
  --input "/path/to/book.pdf" \
  --mode full-book \
  --tone "light self-study Burmese" \
  --emit-chapters \
  --compact-prompt \
  --collision resume \
  --adapter codex \
  --output "/storage/emulated/0/Download/MMxlate translated documents/book_mm.pdf" \
  --yes --json
```

If installed via `pip install -e .`, `mmxlate` is an alias for `scripts/translate_book.py`.

---

### Option B: Modular 5-Step Pipeline (Maximum Control)

```bash
# 1. Discover files in default Downloads / Documents folders, or inspect a specific file
python3 scripts/inspect_document.py --discover
python3 scripts/inspect_document.py --input "paper.pdf" --json

# 2. Extract DocumentIR & initialize SQLite progress DB
python3 scripts/extract_content.py --input "paper.pdf" --ocr auto --json

# 3. Translate (resumable; reuses already translated blocks automatically)
python3 scripts/translate_document.py \
  --db "workspace/progress/<doc_id>.db" \
  --adapter openai --model gpt-4o-mini \
  --compact-prompt --json

# 4. Rebuild PDF (or EPUB; add --layout-mode preserve-slide|a4-reflow|images-separate for slide decks)
python3 scripts/rebuild_pdf.py \
  --db "workspace/progress/<doc_id>.db" \
  --output "paper_mm.pdf" \
  --mode full-book \
  --notes-mode appendix \
  --json

# Optional: Build reflowable EPUB instead
python3 scripts/rebuild_epub.py \
  --db "workspace/progress/<doc_id>.db" \
  --output "paper_mm.epub" --json

# 5. Run 4-module automated QA gate + visual PNG rendering
python3 scripts/validate_output.py \
  --db "workspace/progress/<doc_id>.db" \
  --pdf "paper_mm.pdf" \
  --glossary config/glossary.json \
  --json
```

---

### Option C: Sanctioned In-Agent Batch Handoff (`batch-export` / `batch-import`)
Ideal when you are chatting with **Claude Code, Codex CLI, Gemini CLI, OpenCode, or Antigravity** and want the active agent session itself to translate exported chunks (note: ad-hoc direct in-chat book translation without the pipeline is forbidden):

```bash
# Export pending chunks into prompts.json
python3 scripts/translate_document.py \
  --db "workspace/progress/<doc_id>.db" \
  --adapter batch-export \
  --batch-file "workspace/temp/prompts.json"

# Ask your CLI agent to read workspace/temp/prompts.json, STYLE.md, and
# schemas/translation_chunk_response.json, translate each chunk, and write responses.json

# Import translated chunks into SQLite (runs schema, placeholder, Zawgyi & glossary checks)
python3 scripts/translate_document.py \
  --db "workspace/progress/<doc_id>.db" \
  --adapter batch-import \
  --batch-file "workspace/temp/responses.json"
```

---

## 2. Example Prompts for CLI Agents

You can simply tell your CLI agent:

- *"Inspect `~/Downloads/book.pdf` using MMxlate, translate Chapter 1 into Burmese Unicode, rebuild the PDF, and run `validate_output.py`."*
- *"Use `batch-export` on `workspace/progress/<doc_id>.db`, translate all pending chunks following `STYLE.md` and `config/glossary.json`, import them, and verify the rendered PNG pages."*
- *"Translate `novel.epub` using `config/glossary_fiction.json` and `--tone fiction_narrative`, then export both EPUB and PDF."*

---

## 3. Tone Presets, Glossaries & Translation Notes

### Tone Presets (`--tone`, `--doc-type`, `--mixed-register`)
Priority order: explicit `--tone` / `--register` > `--doc-type` > auto-detected document type (suggestion only) > default.

**Detected/default tone (including `academic_paper`) is only a suggestion, never a lock.** For example, you can translate an academic paper like *Matrix Calculus* with `--tone "light self-study Burmese"` and your custom tone always wins. When `--tone` is omitted, `--intake` / `--dry-run` exits `2` (`tone_confirmation_required`) so you can confirm a preset or supply a custom tone.

Available presets:
- `default` — clear, natural self-study / formal-neutral Burmese (keeps established English technical/math terms)
- `academic_paper` — formal research tone with strict mathematical/terminology fidelity
- `textbook_tutorial` — pedagogical, approachable explanations for learners
- `technical_manual` — concise instructional imperative Burmese
- `legal_document` — formal, clause-accurate register
- `business_report` — crisp executive/analytical Burmese
- `general_article` — readable journalistic/essay tone
- `fiction_narrative` — literary narrative style (pair with `--glossary config/glossary_fiction.json`)

Add `--mixed-register` to keep prose accessible while keeping theorems, definitions, and math strictly formal. Use read-only `--intake` to inspect slot/tone/layout suggestions without creating `.mmxlate/manifest.json`, or `--dry-run` + `--confirm-plan <plan_hash>` (`--yes` when all slots, `--tone`, and any slide `--layout-mode` are explicit) to confirm and run.

### Slide-Deck Layout Modes (`--layout-mode`)
When a PDF is detected as a landscape slide deck (`>= 70%` pages with `w > h * 1.15`), pre-flight intake asks back with exit code `2` (suggesting `preserve-slide` without locking; non-slide portrait docs auto-resolve to `a4-reflow` silently):
- `preserve-slide` *(suggested for slide decks)*: landscape Typst pages matching source aspect (`16:9` / `4:3`), compact typography, side-by-side visuals, inline UI icons, and unclipped continuation flow.
- `a4-reflow`: portrait A4 with `<= 38%` paired image height cap + keep-together (preventing orphan image pages).
- `images-separate`: portrait A4 prose with `[ပုံ N]` markers and a dedicated Visuals Appendix.

### Translation Notes (`--notes-mode`)
- `appendix` *(default)*: appends verified non-dismissed Burmese Translation Notes (`extraction_uncertainty`, `possible_source_error`, `terminology_ambiguity`) at the end of the PDF.
- `chapter-end`: inserts notes at the end of each chapter.
- `none`: omits notes from PDF output (notes remain stored in SQLite).
- `--notes-overrides <file.json>`: confirm, edit, or dismiss specific notes by `note_id`.

---

## 4. Handling Scanned PDFs & Math-Heavy Papers

- **OCR Mode (`--ocr auto|force|off`):**
  - `auto` *(default)*: automatically runs local Tesseract OCR (`300 DPI`) **only** on scanned/mixed pages while guarding clean digital text/math pages from accidental OCR.
  - Low-confidence OCR blocks (`--ocr-min-conf 70.0`) and scanned equation crops appear under `manual_review_items`.
- **Math-Heavy Books:**
  - Always pass `--compact-prompt` to reduce per-chunk token overhead while still validating `STYLE.md` SHA-256.
  - Never alter `[[IMATH_NNN]]`, `[[MATH_NNN]]`, or `[[CODE_NNN]]` tokens inside translations.

---

## 5. Resuming & Selective Cache Reuse

MMxlate tracks translation state per block in `workspace/progress/<doc_id>.db`:
- **Interrupted run:** Re-run the exact same command — already-translated blocks are skipped automatically.
- **Retry only failed blocks:** Add `--retry-failed`.
- **Force re-translation:** Add `--force`.
- **Automatic selective invalidation:** If you edit `STYLE.md`, modify specific terms in `config/glossary.json`, change `--tone`, or update the source file, only the affected blocks/chapters are invalidated and re-translated; verified chapters are reused with `0` model calls.

---

## 6. Understanding the 4-Module QA Gate

`scripts/validate_output.py` runs 4 independent verification modules and outputs both JSON & Markdown reports in `workspace/reports/`:

1. **`completeness`**: Verifies `completed_blocks == total_blocks`, zero unprocessed OCR pages, zero Zawgyi sequences, zero leaked `[[IMATH_NNN]]`/`[[CODE_NNN]]` placeholders, and valid Translation Notes.
2. **`terminology`**: Checks glossary adherence across chapters, flags language drift, and tracks `unresolved_terms`.
3. **`structure`**: Checks numeric parity (Myanmar/ASCII digits), equation/unit/citation parity, table row/column consistency, heading hierarchy, and non-empty math text layers.
4. **`rendering`**: Runs `qpdf --check`, inspects PDF fonts & outline/TOC consistency (`မာတိကာ` must not duplicate inside `#outline`), checks source-aware visual parity (`missing_source_raster_figures`, `dropped_source_icons`, `missing_source_vector_diagrams`, `image_text_page_separation`, `slide_orientation_mismatch`), detects page overflow or element clipping, verifies source SHA-256 immutability, and renders PNG previews for visual check.

---

## 7. Troubleshooting

| Symptom | Likely Cause / Fix |
|---|---|
| `typst: command not found` or missing font boxes (`□`) | Run `python3 scripts/doctor.py`, install `typst` and Myanmar/Math fonts, or set `MMXLATE_FONT_PATHS`. |
| `Suspected Zawgyi encoding` error | Ensure your model/input emits standard **Myanmar Unicode (U+1000–U+109F)**, never Zawgyi. |
| `ocr_pages_unprocessed` blocking QA completion | Re-extract with `--ocr auto` and verify `tesseract` is installed. |
| API timeout on large chunks or slow Termux network | Lower `--max-chars-per-chunk 2200 --max-blocks-per-chunk 8 --compact-prompt`, increase `--timeout 300`, or re-run with `--retry-failed`. |
| Corrupted output when writing to Android `/storage/emulated/0` | Built-in `deliver_pdf_atomically` handles Termux FUSE storage automatically — make sure you do not write directly to the source input path. |
| Local `tests/` skip PDF integration checks | Integration checks against sample PDFs in `/storage/emulated/0/Download/` skip automatically when those local PDFs are absent (expected on CI/desktop). |
