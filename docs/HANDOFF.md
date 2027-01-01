# MMxlate Developer & Agent Handoff

Operational starting guide for developers and CLI coding agents working in `/data/data/com.termux/files/home/play-ground/xlate` (`main @ ca9571e`, `2027-01-01`, Slide Layout Stages 1–3 merged via PRs #6–#8).

---

## 1. Environment Quickstart & Core Pipeline

1. **Verify environment, fonts, Typst, PyMuPDF, and `STYLE.md`:**
   ```bash
   python3 scripts/doctor.py
   # Lightweight check without optional external binaries:
   python3 scripts/doctor.py --check-python-only
   ```
2. **Standard Pre-Flight Gate + 5-Step Production Pipeline:**
   ```bash
   # Read-only intake preview (no manifest write; exit 2 if slots/tone need confirmation)
   python3 scripts/inspect_document.py --input "<source.{pdf,epub,docx}>" --intake --json
   # Dry-run gate (persists .mmxlate/manifest.json; exit 4 -> pass --confirm-plan <plan_hash>)
   python3 scripts/translate_book.py --input "<source.{pdf,epub,docx}>" --mode full-book --tone default --collision resume --output "/storage/emulated/0/Download/MMxlate translated documents/<stem>_mm.pdf" --dry-run --json

   # Or modular 5-step pipeline:
   python3 scripts/extract_content.py --input "<source.{pdf,epub,docx}>" --json
   python3 scripts/translate_document.py --db "workspace/progress/<doc_id>.db" --adapter claude --json
   python3 scripts/rebuild_pdf.py --db "workspace/progress/<doc_id>.db" --output "/storage/emulated/0/Download/MMxlate translated documents/<stem>_mm.pdf" --mode full-book --json
   python3 scripts/validate_output.py --db "workspace/progress/<doc_id>.db" --pdf "/storage/emulated/0/Download/MMxlate translated documents/<stem>_mm.pdf" --glossary config/glossary.json --json
   ```
3. **Slide-Deck & Landscape PDFs (`--layout-mode`):**
   When `parsers/pdf.py` detects `>= 70%` landscape pages (`w > h * 1.15`), pre-flight intake blocks with exit code `2` (`layout_mode_confirmation_required`; suggests `preserve-slide` without locking) until `--layout-mode` is passed:
   - `preserve-slide` — landscape Typst matching source aspect ratio (`16:9` / `4:3`), compact spacing, side-by-side figure/chart grids, unclipped continuation pages.
   - `a4-reflow` — A4 portrait with paired image height cap (`<= 38%` body height) + keep-together (no orphan image pages); non-slide default.
   - `images-separate` — A4 portrait prose with `[ပုံ N]` markers + Visuals Appendix.
   ```bash
   python3 scripts/translate_book.py --input "<slides.pdf>" --tone default --layout-mode preserve-slide --dry-run --json
   python3 scripts/rebuild_pdf.py --db "workspace/progress/<doc_id>.db" --output "<slides_mm.pdf>" --layout-mode preserve-slide --json
   ```

---

## 2. Repository Map

| Path | Role | Modification Policy |
|---|---|---|
| `STYLE.md`, `config/glossary.json` | Canonical style & glossary contracts | **DO NOT edit** heuristically; immutable during translation runs |
| `config/style_profiles/` + `engine/style_profiles.py` | Adapted Sagar Core 4 Burmese craft (`<= 400` tokens) & tone overlays (`<= 200` tokens) | Maintain attribution + hard token caps + Western STEM digits (`OD-S1`–`OD-S3`) |
| `engine/context_manager.py`, `engine/translator.py`, `engine/ir.py`, `engine/tone.py` | Chunking protection, prompt assembly, SQLite WAL state store, tone hashing | Preserve `compute_tone_config_hash` compatibility & `[[IMATH/MATH/CODE_NNN]]` spans |
| `processors/mathematics.py`, `processors/signed_exponent_guard.py`, `processors/publisher_italic_guard.py`, `processors/images.py`, `parsers/pdf.py` | Production PDF extraction, Stage 15 C5a & Stage 16 C1 math guards, Stage 3 scrim compositing, vector diagram classification & `12–24pt` inline icon extraction | Fail-closed (`RASTER_FALLBACK`/`RECONSTRUCTION_FAILED` at 300 DPI) — never silently downgrade math; preserve diagram-vs-text-card boundaries |
| `exporters/pdf_exporter.py` | Typst Myanmar exporter (`preserve-slide`, `a4-reflow`, `images-separate`) | Preserve non-slide A4 defaults, unclipped overflow, and `<= 38%` paired slide image height cap |
| `qa/` (`completeness.py`, `terminology.py`, `structure.py`, `rendering.py`) + `scripts/validate_output.py` | 4-module post-translation & rendered PDF QA (including source-aware raster/icon/vector/orientation parity) | Glossary enforced **post-translation only**; never blind pre-replace source text |
| `processors/math_extraction_poc/` & `tests/stage10_*`–`stage16_*` | Isolated math extraction PoC & stage suites | Isolated research PoC; keep separated unless explicitly integrating |
| `processors/hybrid_layout_poc/` & `tests/hybrid_layout_poc/` | Accepted Hybrid Layout + Reflow PoC (`hybrid_layout_ir_v1.0`) | **Production integration NOT authorized yet** (see [DEFERRED.md](DEFERRED.md)) |
| `workspace/progress/*.db*` | Live SQLite translation databases & WAL/SHM sidecars | **NEVER edit/overwrite live `.db` files** directly; copy to temp first if testing |

---

## 3. Canonical Verification Commands

Run from repository root (`/data/data/com.termux/files/home/play-ground/xlate`):

```bash
# 1. Production core + Stage 15/16 + Style Profiles + Slide Layout Stages 1–3 regression suite
python3 -m unittest \
  tests/test_cli_intent_slot_gate.py \
  tests/test_style_profiles.py \
  tests/test_mvp_tone_notes_intake.py \
  tests/test_cross_platform_and_adapters.py \
  tests/test_stage15_c5a_production.py \
  tests/test_stage16_c1_production.py \
  tests/test_override_registry.py \
  tests/test_math_fidelity_safeguards.py \
  tests/test_slide_layout_askback_and_visual_qa.py \
  tests/test_slide_layout_stage2_exporter.py \
  tests/test_slide_layout_stage3_diagrams_icons.py

# 2. Hybrid Layout Preservation + Reflow PoC suite (isolated)
python3 -m unittest tests/hybrid_layout_poc/test_hybrid_layout_poc.py

# 3. Isolated Stage 15 & Stage 16 PoC regression suites
python3 -m unittest \
  tests/stage15_c5a_signed_exponent/test_stage15_c5a.py \
  tests/stage16_c1_publisher_italic/test_stage16_c1.py
```

---

## 4. Non-Negotiable Invariants

1. **Never silently downgrade mathematical content:** If native Typst reconstruction cannot be verified, preserve the source and emit explicit 300-DPI fallback / uncertainty notes (`[မူရင်းသံသယ — စစ်ဆေးရန်]`). Never mark a PDF complete without all 4 `validate_output.py` modules passing **and** visually inspecting rendered 300-DPI output crops.
2. **Protect `STYLE.md`, `MathIR v1.0`, and `workspace/progress/*.db*`:** Never mutate `STYLE.md` or live SQLite progress databases, and preserve `processors/math_ir.py` contracts.
3. **Preserve placeholders & STEM digits:** Keep `[[IMATH_NNN]]`, `[[MATH_NNN]]`, and `[[CODE_NNN]]` tokens byte-for-byte intact; preserve Western digits (`0-9`) in STEM metrics, equations, tables, units, citations, and dates (`OD-S2`).
4. **Glossary post-translation QA only:** Inject glossary guidance in prompts and verify via `qa/terminology.py` after translation; **never** blind pre-replace English source words before LLM translation.
5. **Myanmar Unicode only:** Zero Zawgyi encoding and zero orphan Myanmar combining marks.
6. **Holdout firewall (evaluate-only, zero tuning):** Never tune rules/thresholds against frozen holdouts:
   - Stage 15 Gate C Holdout (`109` items): `Stage15_C5a_GateC_Holdout_Manifest.txt` (SHA-256 `6703f2c6...`)
   - Stage 16 C1 Holdout: `/storage/emulated/0/Download/Stage 15 holdout freeze v2-corrected (final).json` (SHA-256 `bfac0f5cc774458007db63f2823a07746736312344dfbceac0e4afa727fbf41d`)
7. **External Skills Licensing Boundary:** `config/style_profiles/` adapts Saturngod's `SKILL.md` definitions (`2026-12-20` explicit permission) with attribution; zero Sagar application code may ever be copied (no open-source `LICENSE` on code). Skipped non-core skills live outside this repo for SkimLingo Cloud (`OD-S4`).

---

## 5. Unverified / Known Scope Gaps (Post-Stage 3)

- **Full fresh `translate_book.py` E2E run on `PhoneSHM`:** Stage 3 verification validated fresh Stage 3 `PDFParser().extract()` + read-only carried-over translations + `rebuild_pdf.py` + `validate_output.py` (`0` errors, `0` warnings across all 21 PNG pages), rather than running a fresh full LLM/adapter translation pass via `translate_book.py`.
- **Slide 10 vertical timeline dots & non-card multi-line icons:** Slide 10 decorative timeline spine/circle markers and multi-icon non-card multiline blocks remain plain prose rendering; see [DEFERRED.md](DEFERRED.md).

---

## 6. Where to Read Next

- Current stage statuses & archive hashes: [STATUS.md](STATUS.md)
- Owner decisions: [DECISIONS.md](DECISIONS.md)
- Deferred backlog & reopen triggers: [DEFERRED.md](DEFERRED.md)
