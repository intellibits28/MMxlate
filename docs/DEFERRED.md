# MMxlate Deferred & Unresolved Register

All deferred, unresolved, and excluded items across Stages 14–16, the Hybrid Layout PoC, and Sagar Skills Adaptation are tracked here with their fail-closed runtime behavior, deferral rationale, and explicit reopen conditions.

---

## 1. Stage 15 (C5a) Deferred Parameters & Open Issues

| Item ID | Scope / Description | Current Status & Runtime Behavior | Reason Deferred / Unresolved | Reopen Condition | External Evidence Reference (SHA-256) |
|---|---|---|---|---|---|
| **`OD-1` / `UI-07` (`G_BS_MAX`, `G_SE_MAX`, `G_DD_MIN`, `G_DD_MAX`, `FB-LARGE`)** | Upper gap bounds, exponent digit-pair spacing bounds, and large-font (`>= 14 pt`) signed-exponent positive acceptance | **PARTIALLY DEFERRED** — fail-closed `AMBIGUOUS` in production; ordinary baseline arithmetic passes across all 3 bands via `BASELINE_JITTER_DEADZONE = 0.03` | `FB-LARGE` calibration shortfall (`20/40` positives, `4/15` multi-digit) and single-PDF `POS-LOOSE` coverage in Gate 2 analysis | Collect disjoint multi-PDF/multi-generator calibration items closing Gate 1 targets + Gate 2 analysis + Gate 3 Owner adoption + fresh holdout validation | Design `ab37c555...`; Gate 3 Addendum (`Stage15_C5a_Closure_Report.md`, `12d49ac2...`) |
| **`OD-4` Option A** | Native Typst emission of accepted signed exponents (`sup`/`sub` or superscript AST reconstruction) | **DEFERRED** — production runs strictly on **`OD-4` Option B** (300 DPI `RASTER_FALLBACK` / `RECONSTRUCTION_FAILED` with source preservation) | Depends on closing `G_BS_MAX`/`G_SE_MAX`/`G_DD_*` bounds and proving end-to-end visual fidelity across bands without silent flattening | Owner authorization of Option A scope + closed geometry bounds + fresh disjoint holdout + 300-DPI visual verification | `Stage15_C5a_Closure_Report.md` (`12d49ac2...`) |
| **`UI-02`** | Excluded symbolic `B2` bases + raised sign -> Row 12 `AMBIGUOUS` handling | **OPEN (`TECHNICAL RECOMMENDATION`)** — `B2` symbolic expressions stay outside `B1` numeric scope, never auto-marked invalid/`REJECTED`, preserved with source + uncertainty | Initial scope restricted to `B1` numeric scientific notation (`DEC-C03`, `DEC-C04`, `OD-3`) | Separate technical review + explicit Owner decision for `B2` symbolic scientific notation | `Stage15_C5a_UI05_OptionA_Adoption_rev7_Addendum.md` (cited in `Stage15_C5a_Closure_Report.md`, `12d49ac2...`) |
| **`UI-03`** | Asymmetry between `U+207A` (Pass 2) and raised ASCII `U+002B` (C5a) | **OPEN (`PROPOSED OWNER DECISION — REVIEW PENDING`)** — raised `U+002B` in C5a scope fails closed to `AMBIGUOUS` (`OD-5`); `U+207A` remains Pass 2 only (`DEC-C02`); does not weaken approved separation | Zero `DIAG-PLUS-U002B` positive controls observed in calibration collection | If `P1` plus-sign scientific notation is scoped later with real multi-generator samples and Owner review | `Stage15_C5a_Closure_Report.md` (`12d49ac2...`) |
| **`UI-06`** | Archive Draft v3 §11.2 Row 20 (`ACCEPTED`) wording | **OPEN (`TECHNICAL RECOMMENDATION`)** — non-blocking documentation alignment | Low-priority historical spec wording alignment | Consolidate if a future unified Stage 15 specification revision is ever issued | `Stage15_C5a_Closure_Report.md` (`12d49ac2...`) |
| **`UI-10`** | Future Gate D/E expansion for Option A / `P1` plus-sign / `B2` symbolic forms | **OPEN (`NOT AUTHORIZED`)** — unapproved scope expansion blocked | Explicitly held outside Stage 15 Gate D–E authorization | Explicit Owner authorization defining scope + fresh disjoint holdout | `Stage15_C5a_Closure_Report.md` (`12d49ac2...`) |

---

## 2. Stage 16 (C1) Diagnostic Carry-Forward

| Item ID | Scope / Description | Current Status & Runtime Behavior | Reason Deferred | Reopen Condition | External Evidence Reference (SHA-256) |
|---|---|---|---|---|---|
| **`S16-EMBEDDED`** | Embedded diagnostic tier (`0/5` exact single-term span, excluded from Stage 16 bar) | **DEFERRED (FAIL-CLOSED)** — C1 skips/fails closed on variable+script spans embedded inside multi-term equations or display-fraction numerators (`A_k^H`, `A_k^T`) so partial splits never corrupt outer structure | Preventing dual-script subscript drops and display-fraction numerator truncation requires full 2D expression scope rather than isolated inline variable+script seeding | Dedicated multi-term inline 2D reconstruction stage with a fresh disjoint holdout + 300-DPI visual verification | `Stage16_C1_Closure_Report.md` (`ab5f13b7...`), `Stage16_C1_Closure_Manifest.txt` (`9007c636...`) |

---

## 3. Hybrid Layout PoC Production Gate & Carried-Forward Findings

| Item ID | Scope / Description | Current Status & Runtime Behavior | Reason Deferred | Reopen Condition | External Evidence Reference (SHA-256) |
|---|---|---|---|---|---|
| **`HYBRID-PROD`** | Integrating `processors/hybrid_layout_poc/` into production translation/PDF export | **NOT AUTHORIZED YET** — PoC accepted (`2026-12-27`), remains isolated from `parsers/pdf.py` and `exporters/pdf_exporter.py` | Three structural findings (H1–H3) discovered during 300-DPI visual inspection must be resolved or bounded before production rollout | Resolve/mitigate H1–H3 + Owner authorization for production integration + full PDF regression + 300-DPI visual sign-off | `Hybrid_Layout_PoC_Acceptance_Report.md` (`75317331...`), `Hybrid_Layout_PoC_Acceptance_Manifest.txt` (`d9f33767...`) |
| **`HYBRID-H1`** | Upstream `PDFParser` equation fragmentation (`BM_LOC03 p.17` Eq. (7)/(8): `blk_0012` vs `blk_0013..0032` & `"Parameters"`) | **OPEN POC FINDING** — reproduced deterministically in PoC metrics | Upstream layout block segmentation splits multi-part display equations before export | Bounded upstream segmentation fix + PoC & production regression verification | `Hybrid_Layout_PoC_Acceptance_Report.md` (`75317331...`) |
| **`HYBRID-H2`** | `typst_probe` syntactic-only limitation (`BM_OA03 p.7` `blk_0002`/`blk_0006` literal slash `⁄` and unextended `√v_hk`) | **OPEN POC FINDING** — Typst compiler syntax success does not catch visual/semantic defects like non-fraction slashes | Typst compilation alone cannot verify 2D mathematical layout equivalence against source geometry | Add semantic/glyph-layout probe checks + mandatory 300-DPI visual diff gate before promotion | `Hybrid_Layout_PoC_Acceptance_Report.md` (`75317331...`) |
| **`HYBRID-H3`** | Pre-existing `v3.db` table-cell plain ASCII math (`blk_0040`, `blk_0111`, `blk_0112`, `blk_0372`) lacking `[[IMATH]]` tokens | **OPEN POC FINDING** — surfaced in `v3.db` table reflow evaluation | Historical extraction DB stored plain ASCII math strings inside table cells instead of protected `[[IMATH_NNN]]` tokens | Table-cell inline math extraction alignment (or safe image/math routing) on fresh extraction before production rollout | `Hybrid_Layout_PoC_Acceptance_Report.md` (`75317331...`) |

---

## 4. Sagar Skills & Adjacent Capabilities

| Item ID | Scope / Description | Current Status | Reason Deferred / Excluded | Reopen Condition | External Evidence Reference (SHA-256) |
|---|---|---|---|---|---|
| **`OD-S1-SECONDARY`** | Secondary Sagar skills (`sagar-fiction`, `sagar-biography`) | **DEFERRED** (`OD-S1`: Core 4 only implemented) | MMxlate priority focus is STEM, academic, technical manuals, and non-fiction reports (`target-my`, `academic`, `nonfiction`, `craft-career`) | Explicit Owner request to extend `config/style_profiles/` to fiction/biography presets + regression test updates | `Sagar_Skills_Audit_and_Adaptation_Design.md` (`c9f57c98...`), `Sagar_Skills_Adaptation_Report.md` (`409647e9...`) |
| **`OD-S4-SKIP-7`** | `7` skipped Sagar skills (`sagar-translated-lit`, `sagar-children-ya`, `sagar-style-mya-than-tint`, `sagar-wuxia`, `sagar-xianxia`, `sagar-xuanhuan`, `sagar-danmei`) | **EXCLUDED FROM MMXLATE / ARCHIVED FOR SKIMLINGO CLOUD** (outside `xlate` repo) | Out of MMxlate domain (C-webnovels, Children/YA, cultural-domesticization persona) or high conflict with literal STEM fidelity & `--compact-prompt` token caps | Remains outside MMxlate unless separately requested; ready for SkimLingo Cloud consumption (deduplicating C-novel shared tables) | `Sagar_Skills_Adaptation_Report.md` (`409647e9...`), `Sagar_Skills_Adaptation_Manifest.txt` (`5f7c2160...`) |
| **`OCR-GEMINI-FALLBACK`** | Gemini Vision / LLM OCR fallback for unreadable/complex math | **DEFERRED / NOT IMPLEMENTED** | Kept outside bounded deterministic geometry and fail-closed 300-DPI crop preservation stages (Stages 14–16) | Separate architecture proposal, cost/quota approval, and fail-closed evaluation harness from Owner | — |

---

## 5. Slide-Deck Visual Layout Follow-Ups (Post Stage 3)

| Item ID | Scope / Description | Current Status & Runtime Behavior | Reason Deferred / Unresolved | Reopen Condition | External Evidence Reference (SHA-256) |
|---|---|---|---|---|---|
| **`SLIDE-TIMELINE-DOTS`** | Vertical timeline spine + colored circular node dots on process slides (e.g. `PhoneSHM` Slide 10: 5 phases with thin `0.7pt` vertical line and `12×12pt` dots) | **DEFERRED** — phase items extract and render cleanly as sequential Burmese paragraphs without the decorative vertical timeline bar | `6` small decorative primitives (`< min_primitives = 8`) along full slide height intentionally excluded from vector diagram cropping | Owner request + vertical timeline node classifier & Typst sidebar marker styling + visual PNG sign-off | `mmxlate-slide-layout-report-2027-01-01.md`, `mmxlate-slide-stage3-report-2027-01-01.md` |
| **`SLIDE-NONCARD-MULTILINE-ICONS`** | Multi-icon attachment to distinct lines inside non-card merged multi-line paragraph blocks (`line_icons` is currently populated for multi-line `is_card` blocks and single `leading_icon_asset` for standalone text blocks) | **DEFERRED** — single-line text blocks and multi-line card blocks (`Slide 4` Quality Gates) render inline `11–12pt` icons cleanly; merged multi-line non-card prose attaches first leading icon only | No failure observed on `PhoneSHM` (`0` icons dropped); non-card multi-line text blocks rarely carry per-line inline icons without card/list segmentation | Multi-icon non-card fixture reproduction + per-line non-card bbox retention in `parsers/pdf.py` | `mmxlate-slide-stage3-report-2027-01-01.md` |
| **`SLIDE-DIAGRAM-LABEL-PHASE2`** | In-diagram English label masking & Burmese `#place(...)` overlay replacement inside cropped vector charts/mockups (e.g. `LIVE`, `RECORD`, `f1 (Hz)`, `S1–S4`) | **DEFERRED (PHASE 2)** — Stage 3 keeps short diagram labels crisp inside 300-DPI vector crops while separating surrounding prose/captions into translatable Burmese blocks | Over-translating micro labels inside plots risks glyph overlap on tight mockups; separated captions/legends carry full Burmese context cleanly | Owner approval + safe background-color sampling & bounding-box text-masking QA on `preserve-slide` | `mmxlate-slide-layout-report-2027-01-01.md` §3.2 |
