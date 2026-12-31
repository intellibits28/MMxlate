# GEMINI.md — Gemini CLI & Antigravity Instructions for MMxlate

Read and follow [`AGENTS.md`](AGENTS.md), [`STYLE.md`](STYLE.md), and [`WORKFLOW.md`](WORKFLOW.md) before performing any translation or code edit.

## Running MMxlate with Gemini CLI or Antigravity

Pure `--intake` (without `--dry-run`) is strictly read-only. Always ask back for any unconfirmed slots/tone (`exit 2`; detected/default tone is only a suggestion, never locked), persist `.mmxlate/manifest.json` with `--dry-run` (`exit 4`), and execute with `--confirm-plan <plan_hash>`:

- **Gemini CLI backend:**
  ```bash
  python3 scripts/translate_book.py \
    --input "<source.{pdf,epub,docx}>" \
    --mode full-book \
    --tone default \
    --collision resume \
    --adapter gemini \
    --output "/storage/emulated/0/Download/MMxlate translated documents/<stem>_mm.pdf" \
    --dry-run --json

  python3 scripts/translate_book.py \
    --input "<source.{pdf,epub,docx}>" \
    --mode full-book \
    --tone default \
    --collision resume \
    --adapter gemini \
    --output "/storage/emulated/0/Download/MMxlate translated documents/<stem>_mm.pdf" \
    --confirm-plan <plan_hash> --json
  ```
- **Antigravity (`agy`) backend:**
  ```bash
  python3 scripts/translate_book.py \
    --input "<source.{pdf,epub,docx}>" \
    --mode full-book \
    --tone default \
    --collision resume \
    --adapter agy \
    --output "/storage/emulated/0/Download/MMxlate translated documents/<stem>_mm.pdf" \
    --dry-run --json

  python3 scripts/translate_book.py \
    --input "<source.{pdf,epub,docx}>" \
    --mode full-book \
    --tone default \
    --collision resume \
    --adapter agy \
    --output "/storage/emulated/0/Download/MMxlate translated documents/<stem>_mm.pdf" \
    --confirm-plan <plan_hash> --json
  ```
- **Sanctioned in-session translation mode (`batch-export` / `batch-import`; never ad-hoc direct in-chat book translation):**
  See [`AGENTS.md`](AGENTS.md) to translate chunks directly inside the active agent session without spawning nested CLI subprocesses.
