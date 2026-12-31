# CLAUDE.md — Claude Code Instructions for MMxlate

Read and follow [`AGENTS.md`](AGENTS.md), [`STYLE.md`](STYLE.md), and [`WORKFLOW.md`](WORKFLOW.md) before performing any translation or code edit.

## Running MMxlate with Claude Code

- **Nested CLI mode (Pre-Flight `--dry-run` -> `--confirm-plan <plan_hash>`):**
  Pure `--intake` is read-only (no `.mmxlate/manifest.json` write). Always ask back for any unconfirmed slots/tone (`exit 2`; detected/default tone is a suggestion only), run `--dry-run` (`exit 4`), and confirm with `--confirm-plan <plan_hash>`:
  ```bash
  python3 scripts/translate_book.py \
    --input "<source.{pdf,epub,docx}>" \
    --mode full-book \
    --tone default \
    --collision resume \
    --adapter claude \
    --output "/storage/emulated/0/Download/MMxlate translated documents/<stem>_mm.pdf" \
    --dry-run --json

  python3 scripts/translate_book.py \
    --input "<source.{pdf,epub,docx}>" \
    --mode full-book \
    --tone default \
    --collision resume \
    --adapter claude \
    --output "/storage/emulated/0/Download/MMxlate translated documents/<stem>_mm.pdf" \
    --confirm-plan <plan_hash> --json
  ```
- **Sanctioned in-session translation mode (recommended when Claude Code is your active session; never ad-hoc in-chat translation):**
  Use `--adapter batch-export` -> translate chunks directly against `schemas/translation_chunk_response.json` and `STYLE.md` -> `--adapter batch-import` -> `rebuild_pdf.py` -> `validate_output.py` (see [`AGENTS.md`](AGENTS.md)).

## Verification Before Reporting Completion

Always run after code or translation changes:
```bash
python3 scripts/doctor.py
python3 -m unittest discover -s tests -v
```
And for any translated document, run `scripts/validate_output.py` (`errors == 0`) plus visual inspection of rendered page PNGs.
