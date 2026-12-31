# MMxlate Owner Decisions Log

Canonical ledger of binding Owner decisions across recent stages (`2026-12-24` through `2026-12-31`). Supporting full reports live in the external Downloads evidence archive referenced below by SHA-256.

---

## 1. Documentation & Governance (`2026-12-27`)

- **GitHub Repository as Single Source of Truth:** Owner approved (`2026-12-27`) making `~/play-ground/xlate` (`docs/STATUS.md`, `docs/DEFERRED.md`, `docs/DECISIONS.md`, `docs/HANDOFF.md`) the authoritative project record. Downloads reports remain an external evidence archive referenced by filename and SHA-256 hash — **never** copied into Git.
- **Authorized Commit & Push (`2026-12-27`):** Owner authorized committing and pushing the verified Stage 15, Stage 16, Hybrid PoC, Sagar Core 4, and Documentation Realignment work on `main` -> `origin/main` (`intellibits28/MMxlate`) in logical commits, keeping local `.db`/WAL/SHM, backups, generated reports, and `pdfpositivecintrol.py` excluded.

---

## 2. Stage 15 — C5a Signed-Exponent Integrity (`2026-12-24` – `2026-12-26`)

1. **`UI-01` (Signed Exponents Only):** Approved `2026-12-24` — C5a covers raised signed scientific exponents (`3×10⁻⁶`) only; unsigned superscripts remain under Pass 2.
2. **`UI-04` (`baseline_context` Rules):** Approved `2026-12-24` — six conservative fail-closed rules requiring `>= 2` coherent standalone baseline main items or returning `AMBIGUOUS` (no guessing/fabrication).
3. **`DEC-C01` – `DEC-C04` & `OD-2` – `OD-5`:** Approved `2026-12-25`:
   - `DEC-C01`: Explicit `baseline_context` contract; missing/incomplete -> `AMBIGUOUS`.
   - `DEC-C02`: `U+207A` stays Pass 2 only; never merge with ASCII `U+002B`.
   - `DEC-C03` / `DEC-C04` / `OD-3`: C5a initial scope is **`B1` numeric scientific notation only**; `B2` symbolic bases remain out of scope and fail closed with source preservation + uncertainty (never auto-`REJECTED`).
   - `OD-2`: `M2` `glyph_lookup` contract.
   - `OD-4`: **Option B** — fail closed (`RASTER_FALLBACK` / `RECONSTRUCTION_FAILED`), never silent subtraction flattening.
   - `OD-5`: Raised `U+002B` in C5a scope -> `AMBIGUOUS`, never `BinaryOpNode(ADD)`.
4. **`UI-08` & `UI-09` Closures (`2026-12-26`):** Accepted `UI-08` citation/crop audit (`3/3` arithmetic controls) and `UI-09` provenance reconciliation (`7/9` clean discovery items).
5. **`OD-1` / `UI-07` Partial Threshold Adoption (`2026-12-26`, `rev5`):** Adopted `9` normalized thresholds for `FB-SMALL` + `FB-BODY` (`S_MAX_RATIO = 0.931`, `S_DIFF_MAX = 0.05`, `R_MIN_BASE = 0.1407`, `R_MIN_CY = 0.0242`, `H_TALL_RATIO = 1.7068`, `R_MAX_BASE = 0.6613`, `ALIGN_BASE_TOL = 0.05`, `G_BS_MIN = -0.072`, `G_SE_MIN = -0.1099`) plus `BASELINE_JITTER_DEADZONE = 0.03` across all 3 bands; deferred `G_BS_MAX`, `G_SE_MAX`, `G_DD_MIN`, `G_DD_MAX`, and `FB-LARGE` positive acceptance.
6. **`UI-05` Option A (`2026-12-26`, `rev7`):** Adopted interior-dot regex `^[0-9]+(\.[0-9]+)?$` on `base.glyph_ids` (dot forbidden in exponent) and two-layer `glyph_id` uniqueness checks.
7. **Gate B Spec Approval & Gate C Holdout Freeze (`2026-12-26`, `rev6`/`rev8`):** Approved Draft v4 + addenda and froze `109`-item Gate C holdout (`Stage15_C5a_GateC_Holdout_Manifest.txt`, SHA-256 `6703f2c6...`, immutable; zero tuning).
8. **Option A Line-Context Threading (`rev9`), Gate D Acceptance (`rev10`), Gate E Integration & Stage Closure (`rev11`, `2026-12-26`):** Accepted end-to-end Gate E integration (`91/91` tests PASS, `0` non-C5a regressions) and closed Stage 15 (`Stage15_C5a_Closure_Report.md`, SHA-256 `12d49ac2...`).

---

## 3. Stage 16 — C1 Publisher-Italic Variable+Script Inline Integrity (`2026-12-26` – `2026-12-27`)

1. **Isolated PoC Authorization & Acceptance (`2026-12-26`):** Authorized Primary A seeding + Guard C under `Revised2` spec without changing `MathIR v1.0`; accepted PoC (`7/7` primary exact, `0/14` controls on frozen holdout `bfac0f5c...`).
2. **Dual-Script & Display-Fraction Fix (`2026-12-27`):** Authorized guard preventing single-script seeding from dropping adjacent subscripts (`A_k^H`) or splitting display-fraction numerators.
3. **Production Integration Acceptance & Closure (`2026-12-27`):** Accepted `processors/publisher_italic_guard.py` + `processors/mathematics.py` integration (`94/94` prod + `25/25` PoC tests PASS, `72`-page benchmark clean, backup hash verified `fe6142d3e9fe57aa4664e3d8e2f486f140b617dec6e18593737913ca3569f1a7`) and closed Stage 16 (`Stage16_C1_Closure_Report.md`, SHA-256 `ab5f13b7...`).

---

## 4. Hybrid Layout Preservation + Reflow PoC (`2026-12-27`)

1. **Six Architectural Decisions (`2026-12-27`):** Approved (1) 300-DPI image fallback + uncertainty report, (2) block+element granularity, (3) innermost-wins resolution, (4) separate `hybrid_layout_ir_v1.0` leaving `MathIR v1.0` untouched, (5) Source/NFC content-SHA-256 override registry, (6) Matrix Calculus + Stage 16 benchmark evaluation with untouched holdouts and mandatory 300-DPI visual verification.
2. **PoC Acceptance (`2026-12-27`):** Accepted isolated PoC (`22/22` tests, `82/82` completeness, `14/97` fallbacks) with H1–H3 findings carried forward; **production integration NOT authorized yet** (`Hybrid_Layout_PoC_Acceptance_Report.md`, SHA-256 `75317331...`).

---

## 5. Sagar Skills Audit & Adaptation (`2026-12-27`)

- **License & Source Boundary:** Adapted only `SKILL.md` definitions under Saturngod's `2026-12-20` explicit skill-copy permission (`https://sagar.myanmars.app/skills`); **zero Sagar application source code copied** (no `LICENSE` on code).
- **`OD-S1` Scope:** Implement Core 4 only (`sagar-target-my`, `sagar-academic`, `sagar-nonfiction`, `sagar-craft-career`); defer secondary (`fiction`, `biography`).
- **`OD-S2` Numerals Policy:** Preserve Western digits (`0-9`) in STEM equations, tables, metrics, units, citations, and dates.
- **`OD-S3` Packaging & Token Caps:** Store adapted overlays under `config/style_profiles/` with hard limits of `<= 400` core tokens (`360`) and `<= 200` tone overlay tokens (`162–182`), enforcing MMxlate precedence (`STYLE.md`, placeholder immutability, fail-closed math, post-translation glossary QA — never pre-replacement).
- **`OD-S4` SkimLingo Cloud Archive:** Exclude all `7` remaining skills from `~/play-ground/xlate` and archive them externally for future SkimLingo Cloud use (`Sagar_Skills_Adaptation_Report.md`, SHA-256 `409647e9...`).

---

## 6. Intent Gate, Tone Ask-Back & Initial GitHub Release `v1.4.0` (`2026-12-31`)

- **6-Slot Pre-Flight & HITL Dry-Run Gate (PR #1, `32d872a`):** Explicit `--glossary` paths that do not exist raise `FileNotFoundError` rather than falling back to an empty glossary; `.typ` output mismatch against binary PDF/EPUB is blocked; `--dry-run` persists `.mmxlate/manifest.json` (`schema_version: 1.0`, `plan_hash`) and requires `--confirm-plan <hash>`; Android/Termux default output resolves to `/storage/emulated/0/Download/MMxlate translated documents` (overridable via `--output` or `MMXLATE_OUTPUT_DIR`).
- **Read-Only `--intake` & Never-Lock Tone Confirmation (PR #2, `72129b0`):** Pure `--intake` (without `--dry-run`) is strictly read-only and never writes `.mmxlate/manifest.json`. Detected/default tones (including `academic_paper`) are suggestions only and never locked: agents must ask concise clarifying questions with options (`tone_confirmation`, `slots_ready=False`, exit `2`), and user custom `--tone` always wins. Ad-hoc direct in-chat book translation is forbidden, while the structured `batch-export` -> chunk translation -> `batch-import` workflow is sanctioned.
- **Initial GitHub Release `v1.4.0` (`2026-12-31`):** Tagged as `v1.4.0` (next SemVer minor bump over `pyproject.toml` `1.3.0` from initial open-source commit `4897ff3`), capturing Stage 15, Stage 16, Sagar Core 4, isolated Hybrid Layout PoC (concept-only; production integration remains **not authorized**), PR #1, and PR #2.
