# MMxlate Installation Guide

> **မြန်မာလို မှတ်ချက်:** လက်ရှိတွင် `MMxlate` ကို **Android / Termux** ပေါ်တွင် အပြည့်အဝ စမ်းသပ် optimize လုပ်ထားပါသည်။ Linux, macOS, နှင့် Windows တို့တွင်လည်း Python + Typst + Myanmar fonts များထည့်သွင်း၍ အသုံးပြုနိုင်ပါသည်။ Setup ပြီးတိုင်း `python3 scripts/doctor.py` ဖြင့် စစ်ဆေးပါ။

---

## 1. Prerequisites Overview

| Dependency | Required? | Purpose |
|---|---|---|
| **Python >= 3.10** | Required | Pipeline runtime & CLI tools |
| **Typst (`typst`)** | Required for PDF | Compiles Myanmar Unicode + 2D math PDFs |
| **Myanmar Unicode Fonts** | Required for PDF | `Pyidaungsu`, `Noto Serif Myanmar`, `Noto Sans Myanmar`, or `Padauk` |
| **Math Fonts** | Recommended | `New Computer Modern Math` (bundled with Typst), `STIX Two Math`, `DejaVu Math TeX Gyre` |
| **Tesseract OCR (`tesseract`)** | Optional (OCR) | Needed only for scanned / image-only PDF pages |
| **qpdf (`qpdf`)** | Optional (QA) | Structural PDF integrity verification (`qpdf --check`) |
| **Poppler (`pdfinfo`, `pdffonts`)** | Optional (QA) | PDF metadata & embedded font inspection |

---

## 2. Platform Setup

### A. Android / Termux *(Primary & Battle-Tested)*

1. **Grant shared storage access & install system packages:**
   ```bash
   termux-setup-storage
   pkg update && pkg upgrade -y
   pkg install -y python typst tesseract qpdf poppler git
   ```
   *(If you need Burmese OCR or English+Burmese traineddata for Tesseract: `pkg install tesseract-data-eng tesseract-data-mya` where available.)*

2. **Install Myanmar & Math Fonts for Typst:**
   Copy `.ttf` / `.otf` files (`Pyidaungsu`, `NotoSerifMyanmar`, `NotoSansMyanmar`, `DejaVuMathTeXGyre`) into Termux's font directory:
   ```bash
   mkdir -p "$PREFIX/share/fonts/TTF"
   # Copy your Myanmar & Math TTF files into $PREFIX/share/fonts/TTF/
   typst fonts --font-path "$PREFIX/share/fonts/TTF" | grep -iE "myanmar|pyidaungsu|math"
   ```

3. **Clone & Install Python Dependencies:**
   ```bash
   git clone https://github.com/intellibits28/MMxlate.git
   cd MMxlate
   pip install -r requirements.txt
   python3 scripts/doctor.py
   ```

---

### B. Linux (Ubuntu / Debian / Arch)

1. **System packages & fonts:**
   ```bash
   # Ubuntu / Debian
   sudo apt update
   sudo apt install -y python3 python3-pip python3-venv tesseract-ocr qpdf poppler-utils fonts-noto-core fonts-dejavu

   # Arch Linux
   # sudo pacman -S python python-pip typst tesseract qpdf poppler noto-fonts ttf-dejavu
   ```
   On Ubuntu/Debian, install **Typst** via the official release binary, `cargo install --locked typst-cli`, or Homebrew/Snap, and install Myanmar fonts (`Noto Serif Myanmar`, `Noto Sans Myanmar`, or `Pyidaungsu`) into `~/.local/share/fonts/` or `/usr/share/fonts/`.

2. **Install MMxlate:**
   ```bash
   git clone https://github.com/intellibits28/MMxlate.git
   cd MMxlate
   python3 -m venv .venv && source .venv/bin/activate
   pip install -e .
   python3 scripts/doctor.py
   ```

---

### C. macOS (Homebrew)

1. **System packages:**
   ```bash
   brew install python typst tesseract qpdf poppler
   ```
2. **Myanmar Fonts:**
   Install `Noto Sans Myanmar` / `Noto Serif Myanmar` (from Google Fonts or `brew install --cask font-noto-sans-myanmar font-noto-serif-myanmar`) or `Pyidaungsu` into `~/Library/Fonts/`.
3. **Install MMxlate:**
   ```bash
   git clone https://github.com/intellibits28/MMxlate.git
   cd MMxlate
   python3 -m venv .venv && source .venv/bin/activate
   pip install -e .
   python3 scripts/doctor.py
   ```

---

### D. Windows (PowerShell + Winget / Scoop)

1. **Install Python, Typst, Tesseract, and qpdf:**
   ```powershell
   winget install Python.Python.3.12 Typst.Typst UB-Mannheim.TesseractOCR qpdf.qpdf
   ```
   Install `Noto Serif Myanmar` / `Noto Sans Myanmar` / `Pyidaungsu` fonts by right-clicking `.ttf` files → **Install for all users** (or copy to `%LOCALAPPDATA%\Microsoft\Windows\Fonts`).
2. **Install MMxlate:**
   ```powershell
   git clone https://github.com/intellibits28/MMxlate.git
   cd MMxlate
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -e .
   python scripts\doctor.py
   ```

---

## 3. Environment Variables (Cross-Platform Overrides)

| Variable | Purpose | Example |
|---|---|---|
| `MMXLATE_OUTPUT_DIR` | Override default output folder | `export MMXLATE_OUTPUT_DIR="$HOME/TranslatedBooks"` |
| `MMXLATE_FONT_PATHS` | Extra font search paths (`:` on POSIX, `;` on Windows) | `export MMXLATE_FONT_PATHS="$HOME/my_fonts"` |
| `OPENAI_API_KEY` | API key for `--adapter openai` (OpenAI / OpenRouter / Ollama / vLLM) | `export OPENAI_API_KEY="sk-..."` |
| `OPENAI_BASE_URL` | Custom OpenAI-compatible endpoint URL | `export OPENAI_BASE_URL="http://localhost:11434/v1"` |
| `OPENAI_MODEL` | Default model when `--model` is omitted | `export OPENAI_MODEL="gpt-4o-mini"` |
| `MMXLATE_CLI_CMD` | Custom CLI command template for `--adapter cli` | `export MMXLATE_CLI_CMD="my-llm-cli --json -"` |

---

## 4. Configuring Translation Backends (CLI Agents & APIs)

Pick **any** of the following:

1. **Claude Code CLI (`--adapter claude`):** Install Claude Code (`claude`), authenticate once, then run with `--adapter claude`.
2. **OpenAI Codex CLI (`--adapter codex`):** Install Codex CLI (`codex`), authenticate once, then run with `--adapter codex`.
3. **Gemini CLI (`--adapter gemini`):** Install Gemini CLI (`gemini`), authenticate once, then run with `--adapter gemini`.
4. **Antigravity CLI (`--adapter agy`):** Available when `agy` is on `PATH`.
5. **Custom CLI (`--adapter cli --cli-cmd "..."`):** Pipes chunk prompt to stdin and parses JSON stdout.
6. **OpenAI-Compatible API (`--adapter openai`):** Works with OpenAI, OpenRouter, Groq, Together, DeepSeek, Ollama, LM Studio, or vLLM.
7. **In-Agent Batch Mode (`--adapter batch-export` / `batch-import`):** Zero extra API setup — works inside **any** AI coding agent session!

---

## 5. Verify Your Setup

```bash
python3 scripts/doctor.py
python3 -m unittest discover -s tests -v
```

If `[OK] Core MMxlate PDF/EPUB pipeline dependencies are ready.` is printed and unit tests pass, you are ready to translate!
