# MMxlate Project Status

- **Single Source of Truth:** This GitHub repository (`/data/data/com.termux/files/home/play-ground/xlate`) is the canonical source of truth for MMxlate code, configuration, tests, and governance records (`2026-12-31`, `v1.4.0` initial GitHub release; see [`CHANGELOG.md`](../CHANGELOG.md)).
- **External Evidence Archive Policy:** Historical stage reports, raw benchmarks, visual crop audits, and manifests live outside the repository under `~/storage/downloads/MMxlate/` as an immutable evidence archive referenced by SHA-256 digest only (never copied into Git).
- **Version Control Boundary:** Owner authorized committing and pushing the verified Stage 15, Stage 16, Hybrid PoC, Sagar Core 4, and Documentation Realignment changes on `main` to `origin` (`intellibits28/MMxlate`, `2026-12-27`), excluding local `.db`/WAL/SHM, backups, generated reports, and `pdfpositivecintrol.py`.

---

## 1. Current Milestone Summary

| Workstream / Stage | Status | Primary Repository Components | Key Verified Metrics | External Evidence Archive Reference (SHA-256) |
|---|---|---|---|---|
| **Stage 15 — C5a Inline Signed-Exponent Script Integrity** | **CLOSED** (`2026-12-26`, Gates A–E complete) | `processors/signed_exponent_guard.py`, `processors/mathematics.py`, `parsers/pdf.py`, `tests/test_stage15_c5a_production.py` | `91/91` closure tests PASS; `56`-page benchmark (`12` PDFs): `0/56` crashes, `80` C5a interceptions, `0` non-C5a regressions | `Stage15_C5a_Closure_Report.md` (`12d49ac29cfc9351aeb9f0642b2459889bb96054b669dd7b0ea9644d88fd563d`), `Stage15_C5a_Closure_Manifest.txt` (`9ef547d99520508b2c509f826646633c1f55e0ac68f06de63f1913437f9207e5`) |
| **Stage 16 — C1 Publisher-Italic Variable+Script Inline Integrity** | **CLOSED** (`2026-12-27`, PoC, benchmark, fix & production accepted) | `processors/publisher_italic_guard.py`, `processors/mathematics.py`, `tests/test_stage16_c1_production.py` | `94/94` prod + `25/25` PoC tests PASS; `72`-page benchmark (`16` PDFs): `0/72` crashes, `0` silent dual-script drops, `0` prose leaks; backup archive `fe6142d3e9fe57aa4664e3d8e2f486f140b617dec6e18593737913ca3569f1a7` | `Stage16_C1_Closure_Report.md` (`ab5f13b7f5b95cca355b834dbee762bc6f2b4744798668fd2e8acdc49acab17b`), `Stage16_C1_Closure_Manifest.txt` (`9007c636c019be26d4cf62956653ade1632209ca02dad2b2652e8a57c886ba41`) |
| **Hybrid Layout Preservation + Reflow PoC** | **ACCEPTED — PoC ONLY** (`2026-12-27`; production integration **NOT AUTHORIZED**) | `processors/hybrid_layout_poc/`, `tests/hybrid_layout_poc/` | `22/22` tests PASS; `82/82` block completeness; `8/13` display native, `75/84` inline native, `14/97` 300-DPI fail-closed fallbacks, `0` Zawgyi/orphan marks | `Hybrid_Layout_PoC_Acceptance_Report.md` (`7531733144d58c099dee97bba61dc4a05858e32e63d1cf7fc8da859adcdc3e0c`), `Hybrid_Layout_PoC_Acceptance_Manifest.txt` (`d9f33767c23e7e796b5efe83d775805710479f9c5d622f786a3455623cb7251c`), `Hybrid_Layout_PoC_Manifest.txt` (`398fd3d8f901481196f18686090db51879d5c932e6d6ab0b3fe80e38f6105472`) |
| **Sagar Skills Adaptation (Core 4)** | **IMPLEMENTED** (`2026-12-27`) | `config/style_profiles/`, `engine/style_profiles.py`, `engine/context_manager.py`, `tests/test_style_profiles.py` | Core `360 <= 400` tokens, tone overlays `162–182 <= 200` tokens; compact ratios `0.347–0.404 < 0.55`; `68/68` tests PASS; `7` skipped skills archived outside repo for SkimLingo Cloud | `Sagar_Skills_Audit_and_Adaptation_Design.md` (`c9f57c98b757a70865a74ce90908baea97945fb87bbc58db5f22d547cfe3445a`), `Sagar_Skills_Adaptation_Report.md` (`409647e94568b304735736035fe5d27fbe6c9207573addcb1407e8b6360e048f`), `Sagar_Skills_Adaptation_Manifest.txt` (`5f7c21600c087be120ec919c6c241427d980cb8e1a1b72b262a660a811e4dd0c`) |
| **PR #1 — 6-Slot Intent Check, HITL Dry-Run Gate & Android Output Dir** | **MERGED** (`2026-12-31`, `32d872a`) | `engine/intake.py`, `engine/glossary.py`, `scripts/translate_book.py`, `scripts/inspect_document.py`, `exporters/`, `.github/workflows/ci.yml`, `tests/test_cli_intent_slot_gate.py` | 6-slot validation, `.mmxlate/manifest.json` (`plan_hash`), collision enforcement, Android default output dir (`/storage/emulated/0/Download/MMxlate translated documents`), `5/5` multi-OS CI green | GitHub PR #1 (`32d872a`) |
| **PR #2 — Read-Only `--intake`, Tone Ask-Back Gate & Docs Sync** | **MERGED** (`2026-12-31`, `72129b0`) | `engine/intake.py`, `scripts/inspect_document.py`, `scripts/translate_book.py`, `scripts/translate_document.py`, 8 canonical docs, `tests/test_cli_intent_slot_gate.py`, `tests/test_mvp_tone_notes_intake.py` | Pure `--intake` strictly read-only, `tone_confirmation` exit `2` (never locking `academic_paper`; custom `--tone` wins), `49/49` targeted pytest & `5/5` multi-OS CI green | GitHub PR #2 (`72129b0`), `mmxlate-intake-docs-sync-report-2026-12-31.md`, `mmxlate-pr2-merge-report-2026-12-31.md` |

---

## 2. Related Canonical Docs

- [CHANGELOG.md](../CHANGELOG.md) — Release history and `v1.4.0` initial GitHub release notes.

- [DECISIONS.md](DECISIONS.md) — Chronological Owner approval and architecture decision log.
- [DEFERRED.md](DEFERRED.md) — Deferred, unresolved, and excluded items with explicit reopen conditions.
- [HANDOFF.md](HANDOFF.md) — New developer/agent environment check, repository layout, test suite, and non-negotiable invariants.
