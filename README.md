# MMxlate

**Structure-Preserving, Resumable English-to-Burmese (Myanmar Unicode) Document Translator**

> **မြန်မာလို အကျဉ်းချုပ်:** `MMxlate` သည် English PDF (single/two-column, scanned, mixed), EPUB 2/3, နှင့် DOCX စာအုပ်/စာတမ်းများကို **မူရင်း ဖွဲ့စည်းပုံ၊ ဇယား (table)၊ ပုံ (diagram) နှင့် သင်္ချာညီမျှခြင်း (equation) များ မပျက်စီးဘဲ** စံမြန်မာ Unicode (Zawgyi လုံးဝမဟုတ်) PDF / EPUB အဖြစ် ဘာသာပြန်ပေးသော tool ဖြစ်ပါသည်။ Claude Code, Codex CLI, Gemini CLI, Antigravity (`agy`), OpenAI/Ollama API တို့နှင့် တွဲသုံးနိုင်ပါသည်။

> [!IMPORTANT]
> **Platform Support Status:** `MMxlate` is **currently optimized and battle-tested on Android / Termux**. The codebase uses cross-platform Python paths, OS-aware font discovery, and agent-agnostic adapters so you can also run it on **Linux, macOS, and Windows** (desktop testing & feedback welcome). Run `python3 scripts/doctor.py` to check your environment.

---

## What MMxlate Can Do

- **Multi-Format Document Ingestion:**
  - **Digital PDFs (Single, Two-Column & Landscape Slides):** Band-aware multi-column reading order, landscape slide-deck detection (`--layout-mode preserve-slide|a4-reflow|images-separate` ask-back gate), hero scrim compositing, diagram-vs-text-card classification, inline `12–24pt` UI icons, and single-source Typst TOC (`မာတိကာ`) deduplication.
  - **Scanned & Mixed PDFs:** Streaming per-page classification (`digital`, `scanned`, `mixed`, `blank`) with local Tesseract OCR (`300 DPI`), automatic OCR guardrail (never runs Tesseract on clean digital/math pages), faded-text recovery hints, and honest `manual_review_required` flags.
  - **EPUB 2/3:** Spine-ordered extraction, NCX/NAV TOC mapping, merged tables, SVG/raster figures, and Presentation MathML → native Typst math.
  - **DOCX:** True `w:body` reading order, `Heading 1–6`, `w:gridSpan`/`w:vMerge` tables, embedded images, footnotes, and pure-Python OOXML Math (`m:oMathPara`/`m:oMath`) → native Typst math.
- **Native 2D Math & Borderless Table Reconstruction:**
  - Reconstructs TeX/Computer Modern inline and display math (`CMEX`/`CMSY`/`CMMI`/`CMBX`) into selectable **2D Typst math (`$...$`)**, isolating math fonts from Myanmar body fonts while preserving bold vectors vs. italic scalars.
  - Detects whitespace-aligned borderless tables (without line drawings) and emits structured Typst `#table(...)` blocks.
- **Burmese Typography, Terminology & Tone Control:**
  - Strict Myanmar Unicode normalization & Zawgyi rejection gate (`qa/completeness.py`).
  - Domain glossaries ([`config/glossary.json`](config/glossary.json) for technical/ML docs; [`config/glossary_fiction.json`](config/glossary_fiction.json) for fiction) with context-aware scoping (`context_scope`, `exclude_patterns`).
  - Auto document-type detection & tone presets (`academic_paper`, `textbook_tutorial`, `technical_manual`, `legal_document`, `business_report`, `general_article`, `fiction_narrative`, `--mixed-register`).
  - Structured **Translation Notes** (`--notes-mode appendix|chapter-end|none`) flagging extraction uncertainty or suspected source errors without ever silently mutating `source_text`.
- **Resumable SQLite Progress & Selective Cache Invalidation:**
  - Atomic chunk commits in SQLite (`workspace/progress/<doc_id>.db`), `--retry-failed` recovery, verified chapter reuse (`0` wasted API/agent calls), and SHA-256 invalidation when `STYLE.md`, glossary terms, tone settings, or source files change.
- **Dual Output Formats & 4-Module QA Gate:**
  - Exports publication-grade PDFs via **Typst** (`scripts/rebuild_pdf.py`, supporting portrait A4 and landscape slide decks via `--layout-mode`) and reflowable EPUBs (`scripts/rebuild_epub.py`) with FUSE-safe atomic writes.
  - Verifies every build via `scripts/validate_output.py` (`completeness`, `terminology`, `structure`, `rendering`), `qpdf --check`, and rasterized page PNG inspection.
- **Works With Any CLI Agent or LLM Backend:**
  - Built-in adapters for **Claude Code (`claude`)**, **OpenAI Codex CLI (`codex`)**, **Gemini CLI (`gemini`)**, **Antigravity (`agy`)**, **any custom CLI (`--adapter cli --cli-cmd ...`)**, **OpenAI-compatible HTTP APIs** (OpenAI, OpenRouter, Ollama, vLLM, LM Studio), and **in-agent Batch Handoff (`batch-export` / `batch-import`)**.

---

## Quick Start

### 1. Check Environment & Install Dependencies

```bash
git clone https://github.com/intellibits28/MMxlate.git
cd MMxlate
pip install -r requirements.txt
python3 scripts/doctor.py
```

See [`docs/INSTALL.md`](docs/INSTALL.md) for **Android/Termux**, **Linux**, **macOS**, and **Windows** system packages (`typst`, `tesseract`, `qpdf`, Myanmar & math fonts).

### 2. Translate a Document (Pre-Flight Gate + One-Command Mode)

```bash
# 1. Read-only intake preview (no manifest write; exit 2 with slot/tone suggestions, or 4 when ready)
python3 scripts/translate_book.py --input "/path/to/paper.pdf" --intake --json

# 2. Dry-run gate (persists .mmxlate/manifest.json with plan_hash; exit 4 when ready)
python3 scripts/translate_book.py \
  --input "/path/to/paper.pdf" \
  --mode full-book \
  --tone default \
  --collision resume \
  --adapter claude \
  --output "/storage/emulated/0/Download/MMxlate translated documents/paper_mm.pdf" \
  --dry-run --json

# 3. Execute after confirming plan_hash (or pass --yes once --tone / --mode / --collision are explicit)
python3 scripts/translate_book.py \
  --input "/path/to/paper.pdf" \
  --mode full-book \
  --tone default \
  --collision resume \
  --adapter claude \
  --output "/storage/emulated/0/Download/MMxlate translated documents/paper_mm.pdf" \
  --confirm-plan <plan_hash> --json

# Other backends (non-interactive --yes with explicit tone/mode/collision)
python3 scripts/translate_book.py --input book.epub --adapter codex --mode chapter --chapter 2 --tone fiction_narrative --glossary config/glossary_fiction.json --collision resume --output book_ch02_mm.pdf --yes
python3 scripts/translate_book.py --input doc.docx  --adapter openai --model gpt-4o-mini --mode full-book --tone technical_manual --collision resume --output doc_mm.pdf --yes
```

### 3. Translate Inside Any CLI Agent Session (No Nested CLI Calls)

When running inside Claude Code, Codex CLI, Gemini CLI, OpenCode, or Antigravity, the repo's [`AGENTS.md`](AGENTS.md), [`CLAUDE.md`](CLAUDE.md), and [`GEMINI.md`](GEMINI.md) automatically guide the agent to run the modular pipeline using `--adapter batch-export` → in-session translation → `--adapter batch-import` → `rebuild_pdf.py` → `validate_output.py`.

---

## Documentation

- **[Installation Guide (`docs/INSTALL.md`)](docs/INSTALL.md)** — Termux/Android, Linux, macOS, Windows setup, fonts & backend configuration
- **[User Guide (`docs/USER_GUIDE.md`)](docs/USER_GUIDE.md)** — step-by-step usage, CLI agents, tone presets, glossaries, OCR, EPUB/PDF export & troubleshooting
- **[Agent Guide (`AGENTS.md`)](AGENTS.md)** — universal instructions for CLI coding/translation agents
- **[Operational Runbook (`WORKFLOW.md`)](WORKFLOW.md)** — detailed flag & pipeline reference
- **[Translation Rules (`STYLE.md`)](STYLE.md)** — canonical Burmese translation & notation rules

---

## Architecture

```text
MMxlate/
├── AGENTS.md / CLAUDE.md / GEMINI.md   # Agent-agnostic CLI instructions
├── STYLE.md                            # Canonical Burmese style & notation rules (immutable)
├── WORKFLOW.md                         # Operational pipeline runbook
├── docs/
│   ├── INSTALL.md                      # Termux, Linux, macOS, Windows installation guide
│   └── USER_GUIDE.md                   # Complete user guide & troubleshooting
├── config/
│   ├── glossary.json                   # Technical/ML English-to-Burmese glossary
│   └── glossary_fiction.json           # Fiction/narrative domain glossary
├── schemas/                            # JSON schemas for DocumentIR & chunk responses
├── parsers/                            # Format registry, PDFParser, EPUBParser, DocxParser
├── processors/                         # Math reconstruction, OMML, Tesseract OCR & guardrail
├── engine/                             # IR, SQLite StateStore, adapters, tone, notes, translator
├── exporters/                          # Typst PDF exporter & EPUB exporter
├── qa/                                 # Completeness, terminology, structure, rendering checks
├── scripts/                            # doctor, inspect, extract, translate, rebuild, validate
└── tests/                              # Unit & regression test suite
```

---

## How to Extend MMxlate

`MMxlate` is structured around clean interfaces so you can extend individual layers without touching the rest of the pipeline:

1. **Add a New LLM or CLI Agent Backend (`engine/model_adapter.py`):**
   - Subclass `ModelAdapter` (for HTTP/SDK backends) or `_BaseSubprocessCliAdapter` (for CLI tools) and implement `_build_command(...)` / `translate_chunk(prompt, schema_path, chunk_id=...)`.
   - Register the adapter name in `DocumentTranslator._build_adapter()` ([`engine/translator.py`](engine/translator.py)) and add it to `--adapter` choices in [`scripts/translate_book.py`](scripts/translate_book.py) and [`scripts/translate_document.py`](scripts/translate_document.py).
2. **Add a New Input Format (`parsers/base.py` & `parsers/__init__.py`):**
   - Subclass `BaseParser` in `parsers/`, implement `inspect(source_path)` and `extract(source_path, ...) -> DocumentIR`, and register the extension in `parsers/base.py` (`get_parser()` / `SUPPORTED_EXTENSIONS`). Every downstream stage (SQLite caching, chunking, translation, Typst PDF, EPUB, QA) works automatically once `DocumentIR` is emitted.
3. **Add a New Output Format (`exporters/`):**
   - Consume `DocumentIR` + translated blocks from `StateStore` (`engine/ir.py`) to build a new exporter (e.g., Markdown, DOCX, HTML, or bilingual side-by-side PDF) and expose a thin CLI wrapper in `scripts/rebuild_<fmt>.py`.
4. **Add Domain Glossaries & Tone Presets (`config/`, `engine/tone.py`):**
   - Copy [`config/glossary.json`](config/glossary.json) to `config/glossary_<domain>.json`, customize `preferred_myanmar`, `context_scope`, and `exclude_patterns`, and pass `--glossary config/glossary_<domain>.json`.
   - Add domain detection heuristics and register presets inside [`engine/tone.py`](engine/tone.py) (`TONE_PRESETS`).
5. **Add Custom QA Rules (`qa/` & `scripts/validate_output.py`):**
   - Add domain- or book-specific verification functions in `qa/` (similar to [`qa/matrix_checks.py`](qa/matrix_checks.py)) and wire them into `scripts/validate_output.py` so errors block completion cleanly.
6. **Adapt to Another Target Language:**
   - Replace the target style rules in `STYLE.md`, update the Typst font stack (`body_font` / `heading_font`) in `exporters/pdf_exporter.py`, and swap the Myanmar/Zawgyi script checks in `qa/completeness.py` & `qa/terminology.py` for your target script.

---

## Development & Tests

```bash
python3 scripts/doctor.py
python3 -m unittest discover -s tests -v
```

## License

[MIT License](LICENSE) — Copyright (c) 2026 intellibits28.
