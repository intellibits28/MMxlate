# GEMINI.md — Gemini CLI & Antigravity Instructions for MMxlate

Read and follow [`AGENTS.md`](AGENTS.md), [`STYLE.md`](STYLE.md), and [`WORKFLOW.md`](WORKFLOW.md) before performing any translation or code edit.

## Running MMxlate with Gemini CLI or Antigravity

- **Gemini CLI backend:**
  ```bash
  python3 scripts/translate_book.py \
    --input "<source.{pdf,epub,docx}>" \
    --mode full-book \
    --adapter gemini \
    --output "<output_mm.pdf>" \
    --json
  ```
- **Antigravity (`agy`) backend:**
  ```bash
  python3 scripts/translate_book.py \
    --input "<source.{pdf,epub,docx}>" \
    --mode full-book \
    --adapter agy \
    --output "<output_mm.pdf>" \
    --json
  ```
- **In-session translation mode (`batch-export` / `batch-import`):**
  See [`AGENTS.md`](AGENTS.md) to translate chunks directly inside the active agent session without spawning nested CLI subprocesses.
